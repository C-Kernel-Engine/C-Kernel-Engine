"""Rebuild the MPEG-1 Layer III code trie and synthesis window, offline.

Pass the ISO dist10 lsf/encoder/tables directory from revision
ea3c5ee5fada34e7a53ed1e3fdd447fe11267dca of joncampbell123/iso-dist10.
Only the two standard numerical tables are inputs. No decoder code required.
"""
import hashlib
from pathlib import Path
import re
import sys


def read(directory, name, digest):
    data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected table revision for {name}")
    return data.decode("ascii")


def generate(directory):
    codes = read(directory, "huffcode", "ffe34a6725227e4649eb6104b772e4a96203da2b8a08c5a9912aef403f53cdb7")
    window = read(directory, "dewindow", "0998ea42d245e615c4bac39afe80f5877bd28db084b3992cb0c95d8c66bf5819")
    nodes = []
    roots = [0]*34
    for line in codes.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == ".table":
            table = int(fields[1])
            if int(fields[2]) and not (17 <= table <= 23 or 25 <= table <= 31):
                roots[table] = len(nodes)
                nodes.append([None, None])
        elif fields[0].isdigit():
            index = roots[table]
            bits = fields[-1]
            for bit in map(int, bits[:-1]):
                if nodes[index][bit] is None:
                    nodes[index][bit] = len(nodes)
                    nodes.append([None, None])
                index = nodes[index][bit]
            symbol = int(fields[0])
            if table < 32:
                symbol = 16*symbol + int(fields[1])
            nodes[index][int(bits[-1])] = -1-symbol
    for table in (16, 24):
        roots[table:table+8] = [roots[table]]*8
    coefficients = [round(float(x)*65536) for x in re.findall(r'= *(-?\d+\.\d+)', window)]
    tree = [edge for row in nodes for edge in row]
    if len(coefficients) != 512 or None in tree:
        raise ValueError("incomplete MPEG tables")
    print("""/* ISO/IEC 11172-3 Annex B. Huffman prefix trie (negative leaf = -1-symbol)
 * and synthesis coefficients in units of 2^-16. See docs/site/serving.html#native-mp3. */""")
    for name, values, dtype in (("mp_root", roots, "int16_t"), ("mp_tree", tree, "int16_t"),
                                ("mp_window", coefficients, "int32_t")):
        print(f"static const {dtype} {name}[] = {{")
        for start in range(0, len(values), 12):
            print("    " + ", ".join(map(str, values[start:start+12])) + ",")
        print("};")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
