cmake_minimum_required(VERSION 3.21)
project(leadingfoil LANGUAGES C CXX)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(trained_data.cmake)
write_networks(${CMAKE_CURRENT_BINARY_DIR}/networks.hpp small medium large)
write_trained_range(${CMAKE_CURRENT_BINARY_DIR}/trained_range.hpp)

add_library(leadingfoil leadingfoil.cpp shape.cpp)
target_include_directories(leadingfoil PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_features(leadingfoil PRIVATE cxx_std_20)
set_target_properties(leadingfoil PROPERTIES
  POSITION_INDEPENDENT_CODE ON WINDOWS_EXPORT_ALL_SYMBOLS ON)

if(PROJECT_IS_TOP_LEVEL)
  enable_testing()
  add_executable(example example.c)
  target_link_libraries(example PRIVATE leadingfoil)
  add_test(NAME example COMMAND example)
  set(polar "0 deg: cl 0.272, cd 0.0327.*15 deg: cl 1.966, cd 0.0507")
  set_tests_properties(example PROPERTIES
    PASS_REGULAR_EXPRESSION "${polar}.*cp -0.586.*\\(0.008, 0.026\\)")
endif()
