# aster-macos-acc2d
# Embed MSL source into a C++ raw string header | 2026-12-05
# @link    : https://shezw.com
# @author  : shezw
# @email   : hello@shezw.com

file(READ "${INPUT_FILE}" SHADER_TEXT)
set(OUT_CONTENT "/* Auto-generated from shaders.metal - do not edit */\n")
string(APPEND OUT_CONTENT "#ifndef ASTER_MACOS_ACC2D_EMBED_SHADERS_H\n")
string(APPEND OUT_CONTENT "#define ASTER_MACOS_ACC2D_EMBED_SHADERS_H\n")
string(APPEND OUT_CONTENT "static const char kAsterMacosAcc2DMetalSource[] = R\"ASTER_MSL(\n")
string(APPEND OUT_CONTENT "${SHADER_TEXT}\n")
string(APPEND OUT_CONTENT ")ASTER_MSL\";\n")
string(APPEND OUT_CONTENT "#endif\n")
file(WRITE "${OUTPUT_FILE}" "${OUT_CONTENT}")
