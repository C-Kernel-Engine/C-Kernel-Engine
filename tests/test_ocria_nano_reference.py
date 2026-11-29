import unittest

from scripts.certify_ocria_nano_reference import assess, assess_receipt_table


def page(number, text, font='OCR'):
    return {'page': number, 'text': text, 'text_items': [{'font_name': font}]}


class OCRiaReferenceTests(unittest.TestCase):
    def test_checks_facts_without_accepting_substrings(self):
        result = assess({'pages': [page(1, 'SUBTOTAL 13.39\nTOTAL   13.390\nDATE 2026-11-28')]},
                        [('TOTAL 13.39', 'DATE 2026-11-28')])
        self.assertEqual(result[0]['missing'], ['TOTAL 13.39'])
        result = assess({'pages': [page(1, 'PAY TOMIRA CHEN')]}, [('MIRA CHEN',)])
        self.assertEqual(result[0]['missing'], ['MIRA CHEN'])

    def test_page_order_and_pdf_text_cannot_pass(self):
        for pages in ([page(2, 'ABC'), page(1, 'XYZ')], [page(1, 'ABC', 'Embedded PDF font')]):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                assess({'pages': pages}, [('ABC',)] * len(pages))

    def test_table_requires_item_and_price_in_one_row(self):
        rows = [[{'text': value} for value in row] for row in
                [('OAT MILK', ''), ('', '4.25'), ('RYE BREAD', '5.50'), ('PEARS', '3.00')]]
        result = assess_receipt_table({'blocks': [{'kind': 'merged_table', 'rows': rows}]})
        self.assertEqual(result, {'status': 'FAIL', 'matched': 2, 'expected': 3,
                                  'missing': [['OAT MILK', '4.25']]})


if __name__ == '__main__':
    unittest.main()
