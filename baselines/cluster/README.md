`rebuilt_common.h` is a rewrite of `baselines/common/bench_common.h`, which `.gitignore` leaves out of the repository. The cluster
builds of the published kernels (sm_86, sm_89, sm_120) use it as `bench_common.h`. Same protocol (seed, replicas, cold L2, error check);
the random synthetic masks are not guaranteed to be bit-identical to the original's. Real masks are read from files and are identical.
