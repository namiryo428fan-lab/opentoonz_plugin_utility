set(PLUGIN_NAME OpenCV_DepthMap)
set(PLUGIN_VENDOR Dev)

set(SOURCES
	src/main.cpp)

add_library(${PLUGIN_NAME} SHARED ${HEADERS} ${SOURCES} )

set_target_properties(${PLUGIN_NAME} PROPERTIES
	CXX_STANDARD 17
	CXX_STANDARD_REQUIRED ON
	PREFIX "${PLUGIN_VENDOR}_"
	SUFFIX ".plugin"
	ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../lib"
	LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../lib"
	RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../bin")

add_definitions(-DPLUGIN_NAME=${PLUGIN_NAME})
add_definitions(-DPLUGIN_VENDOR=${PLUGIN_VENDOR})

# ONNX Runtime is loaded dynamically at runtime; only its header is
# needed to build. The DLL itself is read from the plugin's folder.
target_include_directories(${PLUGIN_NAME} PRIVATE
	"${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/onnxruntime-win-x64-1.32.0/include")

target_link_libraries(${PLUGIN_NAME} ${LIBS})