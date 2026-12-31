#!/bin/bash
cd /root/caldera-1010
export PATH=/opt/rocm/core-10.2/bin:$PATH
echo "# configure $(date -Is)"
cmake -B build-1010 -G Ninja -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCHES=gfx1010 -DBASALT_MODELS=qwen4exp -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2 > /root/build1010.log 2>&1
echo "# configure rc=$? $(date -Is)" >> /root/build1010.log
cmake --build build-1010 -j8 --target basalt basalt-device basalt-bench >> /root/build1010.log 2>&1
echo "# build rc=$? $(date -Is)" >> /root/build1010.log
ls -lh build-1010/basalt build-1010/basalt-device build-1010/basalt-bench bin/basalt 2>/dev/null >> /root/build1010.log
echo BUILD1010-DONE >> /root/build1010.log
