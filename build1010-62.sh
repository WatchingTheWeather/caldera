#!/bin/bash
cd /root/caldera-1010
export PATH=/tmp/r62/root/opt/rocm-6.2.4/bin:$PATH
export HIP_PATH=/tmp/r62/root/opt/rocm-6.2.4 ROCM_PATH=/tmp/r62/root/opt/rocm-6.2.4
echo "# configure62 $(date -Is)"
cmake -B build-1010-62 -G Ninja -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCHES=gfx1010 -DBASALT_MODELS=qwen4exp -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_PREFIX_PATH=/tmp/r62/root/opt/rocm-6.2.4 > /root/build1010-62.log 2>&1
echo "# configure rc=$? $(date -Is)" >> /root/build1010-62.log
cmake --build build-1010-62 -j8 --target basalt basalt-device basalt-bench >> /root/build1010-62.log 2>&1
echo "# build rc=$? $(date -Is)" >> /root/build1010-62.log
echo BUILD1010-62-DONE >> /root/build1010-62.log
