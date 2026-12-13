file(MAKE_DIRECTORY "${DST_DIR}")
file(GLOB SHADER_FILES
    "${SRC_DIR}/*.glsl"
    "${SRC_DIR}/*.comp"
    "${SRC_DIR}/*.rgen"
    "${SRC_DIR}/*.rahit"
    "${SRC_DIR}/*.rmiss"
    "${SRC_DIR}/*.rchit"
    "${SRC_DIR}/*.vert"
    "${SRC_DIR}/*.frag"
)
foreach(SF IN LISTS SHADER_FILES)
    get_filename_component(FNAME "${SF}" NAME)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${SF}" "${DST_DIR}/${FNAME}")
endforeach()
