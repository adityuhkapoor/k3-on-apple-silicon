cmake_minimum_required(VERSION 3.27)

project(external_expert_reader_ext LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(
  Python 3.10
  COMPONENTS Interpreter Development.Module
  REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE MLX_ROOT)
find_package(MLX CONFIG REQUIRED)

nanobind_add_module(
  _external_expert_reader
  NB_STATIC
  STABLE_ABI
  LTO
  NOMINSIZE
  NB_DOMAIN
  mlx
  bindings.cpp
  grouped_batch.cpp
  indexed_batch.cpp
  virtual_batch.cpp
  mmap_shard.cpp)

target_link_libraries(_external_expert_reader PRIVATE mlx)
target_compile_options(
  _external_expert_reader
  PRIVATE
  -Wall
  -Wextra
  -Wpedantic)

if(BUILD_SHARED_LIBS)
  target_link_options(
    _external_expert_reader
    PRIVATE
    -Wl,-rpath,@loader_path/../.venv312/lib/python3.12/site-packages/mlx/lib
    -Wl,-rpath,@loader_path)
endif()
