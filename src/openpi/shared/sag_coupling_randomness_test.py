from openpi.shared.sag_coupling_randomness import DEFAULT_SAG_COUPLING_STREAM_INDICES
from openpi.shared.sag_coupling_randomness import derive_sag_coupling_streams


def test_default_sag_coupling_streams_are_eight_independent_streams():
    streams = derive_sag_coupling_streams(
        metadata={"task_suite": "libero_spatial", "task_id": 0},
    )

    assert tuple(stream.stream_index for stream in streams) == DEFAULT_SAG_COUPLING_STREAM_INDICES
    assert len({stream.process_noise_seed for stream in streams}) == 8
    assert len({stream.acceptance_seed for stream in streams}) == 8
    assert all(stream.process_noise_seed != stream.acceptance_seed for stream in streams)
