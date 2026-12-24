#!/usr/bin/env bash
# Cross-platform build script for libysfx_bridge (macOS .dylib / Linux .so).
# Uses Apache-2.0 upstream jpcima/ysfx; pass YSFX_SRC_DIR to reuse an existing checkout.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YSFX="${YSFX_SRC_DIR:-$DIR/ysfx}"
OBJ="$DIR/obj"
mkdir -p "$OBJ"

if [[ ! -d "$YSFX/include" ]]; then
  echo "Cloning upstream jpcima/ysfx into $YSFX ..."
  git clone --depth 1 --recurse-submodules https://github.com/jpcima/ysfx.git "$YSFX"
fi

UNAME_S="$(uname -s)"
case "$UNAME_S" in
  Darwin)
    CC="${CC:-clang}"
    CXX="${CXX:-clang++}"
    OUT="$DIR/libysfx_bridge.dylib"
    LINK_FLAGS="-dynamiclib -O3"
    EXTRA_LIBS="-lpthread"
    ;;
  Linux)
    CC="${CC:-gcc}"
    CXX="${CXX:-g++}"
    OUT="$DIR/libysfx_bridge.so"
    LINK_FLAGS="-shared -O3"
    EXTRA_LIBS="-lpthread -ldl -lm"
    OS_DEFS="-DEEL_TARGET_PORTABLE"
    ;;
  *)
    echo "Unsupported OS: $UNAME_S (build manually on Windows as ysfx_bridge.dll)" >&2
    exit 1
    ;;
esac

COMMON_DEFS="-D_FILE_OFFSET_BITS=64 -DYSFX_NO_GFX -DYSFX_NO_FTS -DWDL_FFT_REALSIZE=8 -DWDL_LINEPARSE_ATOF=ysfx_wdl_atof -DNSEEL_ATOF=ysfx_wdl_atof ${OS_DEFS:-}"
COMMON_INC="-I$YSFX/include -I$YSFX/sources -I$YSFX/thirdparty/WDL/source -I$YSFX/thirdparty/dr_libs"
CFLAGS="-O3 -fPIC -fsigned-char $COMMON_DEFS $COMMON_INC"
CXXFLAGS="-O3 -std=c++17 -fPIC -fsigned-char $COMMON_DEFS $COMMON_INC"

C_SRCS=(
  "$YSFX/thirdparty/WDL/source/WDL/fft.c"
  "$YSFX/thirdparty/WDL/source/WDL/eel2/nseel-caltab.c"
  "$YSFX/thirdparty/WDL/source/WDL/eel2/nseel-cfunc.c"
  "$YSFX/thirdparty/WDL/source/WDL/eel2/nseel-compiler.c"
  "$YSFX/thirdparty/WDL/source/WDL/eel2/nseel-eval.c"
  "$YSFX/thirdparty/WDL/source/WDL/eel2/nseel-lextab.c"
  "$YSFX/thirdparty/WDL/source/WDL/eel2/nseel-ram.c"
  "$YSFX/thirdparty/WDL/source/WDL/eel2/nseel-yylex.c"
)

CXX_SRCS=(
  "$YSFX/sources/ysfx.cpp"
  "$YSFX/sources/ysfx_config.cpp"
  "$YSFX/sources/ysfx_midi.cpp"
  "$YSFX/sources/ysfx_reader.cpp"
  "$YSFX/sources/ysfx_parse.cpp"
  "$YSFX/sources/ysfx_parse_menu.cpp"
  "$YSFX/sources/ysfx_preset.cpp"
  "$YSFX/sources/ysfx_audio_wav.cpp"
  "$YSFX/sources/ysfx_audio_flac.cpp"
  "$YSFX/sources/ysfx_utils.cpp"
  "$YSFX/sources/ysfx_utils_fts.cpp"
  "$YSFX/sources/ysfx_api_eel.cpp"
  "$YSFX/sources/ysfx_api_reaper.cpp"
  "$YSFX/sources/ysfx_api_file.cpp"
  "$YSFX/sources/ysfx_api_gfx.cpp"
  "$YSFX/sources/ysfx_eel_utils.cpp"
  "$DIR/ysfx_bridge.cpp"
)

OBJS=()
for src in "${C_SRCS[@]}"; do
  obj="$OBJ/$(basename "$src").o"
  OBJS+=("$obj")
  "$CC" $CFLAGS -c "$src" -o "$obj" &
done

for src in "${CXX_SRCS[@]}"; do
  obj="$OBJ/$(basename "$src").o"
  OBJS+=("$obj")
  "$CXX" $CXXFLAGS -c "$src" -o "$obj" &
done

wait

"$CXX" $LINK_FLAGS -o "$OUT" "${OBJS[@]}" $EXTRA_LIBS
echo "Built $OUT"
