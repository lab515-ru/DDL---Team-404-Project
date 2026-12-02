# tests/ : calibration and geometry checks (run once per dataset; all passed)
Run from the repo root after `source env.sh`, for example `python tests/test_fusion_mx.py`.
Most tests project labeled people into the cameras and count hits inside the labeled boxes (WILDTRACK 149/149, MultiviewX 947/947
with lens distortion). test_mmp.py and test_mmp_all.py searched the MMPTRACK conventions on a few frames and expect the sample
folders they were run in (data/mmptrack/calib_test): they are a record of how the conventions were found.
test_domains.py checks the domain sampler (same domain on all ranks, disjoint indices, resume).
