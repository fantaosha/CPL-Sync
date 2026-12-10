# CPL-Sync (IROS 2019) -- certifiably correct planar pose-graph optimization with complex numbers.
# The C++ project builds both CPL-Sync and the bundled SE-Sync, with one driver: CPL-Sync <g2o> [CPL|SE] [out]
#
# Build (from the repo root):
#   docker build --progress=plain -t osrr/fantaosha__cpl-sync:demo .
# Run the default demo (CPL-Sync and SE-Sync on the bundled 2D g2o datasets, CPU-only, a few minutes):
#   docker run --rm --name osrr_cplsync osrr/fantaosha__cpl-sync:demo
# Choose datasets / algorithms / per-run timeout:
#   docker run --rm -e DATASETS="intel CSAIL M3500" -e ALGS="CPL" -e TIMEOUT=600 \
#       --name osrr_cplsync osrr/fantaosha__cpl-sync:demo
# Single run with full solver output:
#   docker run --rm osrr/fantaosha__cpl-sync:demo CPL-Sync /opt/cpl-sync/data/2D/intel.g2o CPL
#
# Note: upstream CMake uses -march=native, so the binary is tuned to the build host.
FROM ubuntu:18.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libsuitesparse-dev libblas-dev liblapack-dev python3 \
    && rm -rf /var/lib/apt/lists/*

COPY C++ /opt/cpl-sync/C++
COPY data/2D /opt/cpl-sync/data/2D
# Out-of-source Release build (README: must use the vendored Eigen, which CMake already points to).
RUN mkdir -p /opt/cpl-sync/build && cd /opt/cpl-sync/build \
    && cmake ../C++ -DCMAKE_BUILD_TYPE=Release \
    && make -j"$(nproc)" CPL-Sync \
    && ls -l bin lib

ENV PATH=/opt/cpl-sync/build/bin:$PATH
COPY docker/run_demo.sh docker/summarize.py /opt/cpl-sync/docker/
WORKDIR /opt/cpl-sync
CMD ["bash", "/opt/cpl-sync/docker/run_demo.sh"]
