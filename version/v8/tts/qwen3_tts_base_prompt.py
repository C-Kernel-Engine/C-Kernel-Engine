"""Bind an upstream Base speaker x-vector to the checked talker graph."""
import numpy as np

WIDTH = 1024
SPEAKER_ROW = 4


def check_speaker(vector):
    if (not isinstance(vector, np.ndarray) or vector.dtype != np.float32
            or vector.shape != (WIDTH,) or not np.isfinite(vector).all()):
        raise ValueError('expected a finite FP32 speaker vector of shape (1024,)')
    return vector.copy()


def add_base_speaker(graph):
    """Replace codec row 4 before the existing text/codec prompt assembly."""
    ops = graph['block_types']['text_projection']['body']['ops']
    index = next(i for i, op in enumerate(ops) if op['id'] == 'prompt_assembly')
    assembly = ops[index]['graph_slots']['inputs']
    if assembly['right'] != 'codec_embedding_token':
        raise ValueError('unexpected talker prompt layout')
    for name, shape in {'speaker_vector': [1, WIDTH], 'voice_codec_rows': [7, WIDTH],
                        'voice_left_indices': [7], 'voice_right_indices': [7]}.items():
        graph['activation_buffers'][name] = {'shape': shape}
        graph['activation_bindings'][name] = name
    ops.insert(index, {
        'id': 'bind_base_speaker', 'op': 'indexed_sum_rows_checked',
        'kernel': 'indexed_sum_rows_checked_f32', 'returns_status': True,
        'graph_slots': {'inputs': {'left': assembly['right'], 'right': 'external:speaker_vector',
                                  'left_indices': 'external:voice_left_indices',
                                  'right_indices': 'external:voice_right_indices'},
                        'outputs': {'output': 'voice_codec_rows'}},
        'params': {'L': 7, 'K': 1, 'R': 7, 'C': WIDTH, 'call_constants': {
            'left_elements': 7 * WIDTH, 'left_stride': WIDTH, 'left_rows': 7,
            'right_elements': WIDTH, 'right_stride': WIDTH, 'right_rows': 1,
            'left_index_elements': 7, 'right_index_elements': 7,
            'output_elements': 7 * WIDTH, 'output_stride': WIDTH,
            'rows': 7, 'channels': WIDTH}}})
    assembly['right'] = 'voice_codec_rows'
    graph['name'] += '__base_xvector'
    graph['contract']['runtime_invariants'].update(
        speaker_input='base_xvector_fp32', reference_scope='experimental Base English x-vector only')


def bind_base_speaker(arena, acts, vector):
    def view(name, dtype, count):
        return np.ndarray(count, dtype, buffer=arena, offset=acts[name]['abs_offset'])
    left = view('voice_left_indices', np.int32, 7)
    right = view('voice_right_indices', np.int32, 7)
    left[:] = np.arange(7)
    left[SPEAKER_ROW] = -1
    right.fill(-1)
    right[SPEAKER_ROW] = 0
    view('speaker_vector', np.float32, WIDTH)[:] = vector


# A language-conditioned x-vector prompt starts with three role rows, six
# codec prefix rows, then the first content token paired with codec BOS.
INCREMENTAL_PREFILL_ROWS = 10


def incremental_prompt_plan(context_tokens, max_frames):
    if not 1 <= context_tokens <= max_frames:
        raise ValueError("invalid incremental text or frame capacity")
    remaining = list(range(7, 6 + context_tokens))
    trailing = remaining + [5] + [3] * (max_frames - context_tokens)
    return {
        "left_indices": [0, 1, 2] + [3] * 5 + [4, 6],
        "right_indices": [-1] * 3 + list(range(7)),
        # Each continuation consumes one projected content row, then text EOS,
        # then projected padding while the acoustic model finishes speaking.
        "trailing_text_indices": trailing,
    }


def add_incremental_text(graph, max_frames):
    """Select one projected text row per frame in the generated continuation."""
    from .build_qwen3_tts_second_generated_frame_circuit import copy_ids

    blocks = graph["block_types"]
    for block, name in (("text_projection", "check_valid_prompt_rows"),
                        ("talker_code_feedback", "check_frame_prompt_rows")):
        op = next(op for op in blocks[block]["header"] if op["id"] == name)
        del op["runtime_scalar_bindings"], op["consumes_runtime_lengths"]
        op["params"]["call_constants"].update(extent_affine_source=INCREMENTAL_PREFILL_ROWS,
                                              extent_affine_offset=0)

    graph["activation_buffers"]["trailing_text_indices"] = {"shape": [max_frames], "lifetime": "sequence"}
    graph["activation_bindings"]["trailing_text_indices"] = "trailing_text_indices"
    ops = blocks["talker_code_feedback"]["body"]["ops"]
    add = next(op for op in ops if op["id"] == "feedback_add_projected_pad")
    select = copy_ids("select_trailing_text_row", "external:trailing_text_indices",
                      "feedback_right_indices", max_frames, 1)
    del select["params"]["call_constants"]["source_offset"]
    select["consumes_runtime_lengths"] = ["talker_step_index"]
    select["runtime_scalar_bindings"] = {"source_offset": "talker_step_index"}
    ops.insert(ops.index(add), select)
    add["graph_slots"]["inputs"]["right_indices"] = "feedback_right_indices"
    graph["name"] += "__incremental_text"
    graph["contract"]["runtime_invariants"].update(
        text_conditioning="first token in prefill, remaining text then EOS then pad at each continuation",
        prefill_rows=INCREMENTAL_PREFILL_ROWS, runtime_prompt_rows=INCREMENTAL_PREFILL_ROWS,
        continuation_position="10+step_index")
