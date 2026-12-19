cmake_minimum_required(VERSION 3.25)
project(TAOEnergyLeakage VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(TAO_ENABLE_SANITIZERS "Instrument project code with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

find_package(Geant4 11.4.2 REQUIRED)
find_package(ROOT 6.36 REQUIRED COMPONENTS Core RIO Hist Tree MathCore)

add_library(tao_options INTERFACE)
target_compile_options(tao_options INTERFACE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow>)
if(TAO_ENABLE_SANITIZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    message(FATAL_ERROR "TAO_ENABLE_SANITIZERS requires GCC or Clang")
  endif()
  target_compile_options(tao_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(tao_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
endif()

add_library(tao_core src/Core.cpp src/ReactorSource.cpp src/Config.cpp)
target_include_directories(tao_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(tao_core PUBLIC tao_options)

add_library(tao_source src/IBDSourceSampler.cpp)
target_include_directories(tao_source PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(tao_source SYSTEM PRIVATE ${Geant4_INCLUDE_DIRS})
target_link_libraries(tao_source PUBLIC tao_options ROOT::Core ROOT::RIO ROOT::Hist Geant4::G4particles Geant4::G4global)

add_executable(tao_coincidence
    src/coincidence_main.cpp
    src/Coincidence.cpp
    src/CoincidenceSimulation.cpp
    src/CoincidenceOutput.cpp
    src/CoincidenceMatrices.cpp)
target_include_directories(tao_coincidence SYSTEM PRIVATE ${Geant4_INCLUDE_DIRS})
target_compile_definitions(tao_coincidence PRIVATE ${Geant4_DEFINITIONS})
target_link_libraries(tao_coincidence PRIVATE
    tao_core
    tao_source
    Geant4::G4run
    Geant4::G4physicslists
    ROOT::Core
    ROOT::RIO
    ROOT::Hist
    ROOT::Tree)

include(CTest)
if(BUILD_TESTING)
  add_executable(tao_test_coincidence tests/test_coincidence.cpp src/Coincidence.cpp)
  target_link_libraries(tao_test_coincidence PRIVATE tao_core)
  add_test(NAME coincidence_selection COMMAND tao_test_coincidence)

  add_test(NAME coincidence_help COMMAND tao_coincidence --help)

  add_test(NAME coincidence_reject_budget COMMAND tao_coincidence --events 100001
      --source-table absent.root --output absent.root --job-id test)
  set_tests_properties(coincidence_reject_budget PROPERTIES WILL_FAIL TRUE)

  add_test(NAME coincidence_production_reject_budget COMMAND tao_coincidence --production-matrices --events 1000001
      --source-table absent.root --output absent.root --job-id test)
  set_tests_properties(coincidence_production_reject_budget PROPERTIES WILL_FAIL TRUE)

  add_executable(tao_test_reactor_source tests/test_reactor_source.cpp)
  target_link_libraries(tao_test_reactor_source PRIVATE tao_core)
  add_test(NAME reactor_source COMMAND tao_test_reactor_source)

  add_executable(tao_test_source_sampler tests/test_source_sampler.cpp)
  target_link_libraries(tao_test_source_sampler PRIVATE tao_source ROOT::MathCore)
  add_test(NAME source_sampler COMMAND tao_test_source_sampler)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/ibd_forward_source_ibdxsec.root")
    add_test(NAME frozen_source COMMAND tao_test_source_sampler "${CMAKE_CURRENT_SOURCE_DIR}/data/ibd_forward_source_ibdxsec.root")
  endif()

  add_executable(tao_test_annihilation tests/test_annihilation.cpp)
  target_include_directories(tao_test_annihilation SYSTEM PRIVATE ${Geant4_INCLUDE_DIRS})
  target_compile_definitions(tao_test_annihilation PRIVATE ${Geant4_DEFINITIONS})
  target_link_libraries(tao_test_annihilation PRIVATE tao_core Geant4::G4processes)
  add_test(NAME annihilation_conservation COMMAND tao_test_annihilation)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(
      NAME python_unit_tests
      COMMAND ${Python3_Interpreter_EXECUTABLE} -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p "test_*.py" -v
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
endif()
