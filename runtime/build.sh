#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
py=${SPRITE_PYTHON:-"$HOME/open_sprite_runtime/.venv/bin/python"}
include=${SPRITE_ORT_INCLUDE:-"$HOME/open_sprite_runtime/build/policy_native_stage2/include"}
lib=${SPRITE_ORT_LIBRARY:-"$HOME/open_sprite_runtime/.venv/lib/python3.10/site-packages/onnxruntime/capi/libonnxruntime.so.1.23.2"}
test -f "$include/onnxruntime_cxx_api.h"
test -f "$lib"
mkdir -p build
ankle_flags=()
if [[ ${NABLA_ANKLE_GEOMETRY:-0} == 1 ]]; then ankle_flags+=(-DNABLA_ANKLE_GEOMETRY); fi
g++ -std=c++17 "${ankle_flags[@]}" -O3 -Wall -Wextra -Wpedantic -fPIC -shared -Wl,-z,defs \
    native/xsoma_check.cpp -o build/xsoma_check.so.tmp
mv build/xsoma_check.so.tmp build/xsoma_check.so
ln -sfn "$(realpath "$lib")" build/libonnxruntime.so.1
# Optional offline timing experiment. The controller does not load this library.
if [[ ${NABLA_BUILD_SPLIT_REPLAY:-0} == 1 ]]; then
    g++ -std=c++17 "${ankle_flags[@]}" -O3 -Wall -Wextra -Wpedantic -fPIC -shared -Wl,-z,defs -Wl,-rpath,'$ORIGIN' \
        -isystem "$include" native/split.cpp -Lbuild -l:xsoma_check.so "$lib" -o build/split.so.tmp
    mv build/split.so.tmp build/split.so
fi
g++ -std=c++17 "${ankle_flags[@]}" -O3 -Wall -Wextra -Wpedantic -fPIC -shared -Wl,-z,defs -Wl,-rpath,'$ORIGIN' \
    -isystem "$include" native/controller.cpp native/imu.cpp "$lib" -o build/motion.so.tmp
mv build/motion.so.tmp build/motion.so
g++ -std=c++17 "${ankle_flags[@]}" -O3 -Wall -Wextra -Wpedantic -Wl,-rpath,'$ORIGIN' \
    -isystem "$include" native/sling_inference.cpp "$lib" -o build/sling_inference
for test in test_gamepad_control test_supermimic_core; do
    g++ -std=c++17 -Wall -O2 "tests/$test.cpp" -o "build/$test"
    "build/$test"
done
"$py" -B replay.py "$@"
