cmake_minimum_required(VERSION 3.24)
project(VulkanV10EngineSim LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)

if(DEFINED Vulkan_GLSLC_EXECUTABLE)
  set(GLSLC_EXECUTABLE "${Vulkan_GLSLC_EXECUTABLE}")
else()
  find_program(GLSLC_EXECUTABLE NAMES glslc)
endif()

if(NOT GLSLC_EXECUTABLE)
  message(FATAL_ERROR "glslc not found. Install Vulkan SDK so GLSL can compile to SPIR-V.")
endif()

include(FetchContent)

set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

FetchContent_Declare(
  glfw
  GIT_REPOSITORY https://github.com/glfw/glfw.git
  GIT_TAG 3.4
)

FetchContent_Declare(
  imgui
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG v1.91.8
)

FetchContent_Declare(
  implot
  GIT_REPOSITORY https://github.com/epezent/implot.git
  GIT_TAG v0.16
)

FetchContent_Declare(
  miniaudio
  GIT_REPOSITORY https://github.com/mackron/miniaudio.git
  GIT_TAG 0.11.22
)

FetchContent_MakeAvailable(glfw imgui implot)

FetchContent_GetProperties(miniaudio)
if(NOT miniaudio_POPULATED)
  FetchContent_Populate(miniaudio)
endif()

add_library(imgui_lib STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_demo.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
)

target_include_directories(imgui_lib PUBLIC
  ${imgui_SOURCE_DIR}
  ${imgui_SOURCE_DIR}/backends
)

target_link_libraries(imgui_lib PUBLIC glfw Vulkan::Vulkan)

add_library(implot_lib STATIC
  ${implot_SOURCE_DIR}/implot.cpp
  ${implot_SOURCE_DIR}/implot_items.cpp
  ${implot_SOURCE_DIR}/implot_demo.cpp
)

target_include_directories(implot_lib PUBLIC ${implot_SOURCE_DIR})
target_link_libraries(implot_lib PUBLIC imgui_lib)

set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/engine.comp)
set(SHADER_SPV ${CMAKE_CURRENT_BINARY_DIR}/engine.comp.spv)

add_custom_command(
  OUTPUT ${SHADER_SPV}
  COMMAND ${GLSLC_EXECUTABLE} -O -std=460 ${SHADER_SRC} -o ${SHADER_SPV}
  DEPENDS ${SHADER_SRC}
  COMMENT "Compiling compute shader"
  VERBATIM
)

add_custom_target(engine_shader ALL DEPENDS ${SHADER_SPV})

add_executable(v10_sim
  src/main.cpp
)

add_dependencies(v10_sim engine_shader)

target_include_directories(v10_sim PRIVATE
  ${imgui_SOURCE_DIR}
  ${imgui_SOURCE_DIR}/backends
  ${implot_SOURCE_DIR}
  ${miniaudio_SOURCE_DIR}
)

target_link_libraries(v10_sim PRIVATE
  Vulkan::Vulkan
  glfw
  imgui_lib
  implot_lib
)

target_compile_definitions(v10_sim PRIVATE
  ENGINE_SHADER_PATH="${SHADER_SPV}"
)

if(APPLE)
  target_compile_definitions(v10_sim PRIVATE VK_ENABLE_BETA_EXTENSIONS)
endif()

add_executable(tube_test
  src/tube_test.cpp
)

target_include_directories(tube_test PRIVATE
  ${miniaudio_SOURCE_DIR}
)
