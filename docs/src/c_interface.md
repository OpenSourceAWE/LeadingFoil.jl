# C interface

The folder `cpp/` holds LeadingFoil as a C++20 library with a C interface: the coefficients, the pressure distribution and the profile's shape. It has no dependencies, needs no Julia, and reads no file while it runs: the build compiles the three trained networks of `data/` into it in double precision. It builds on Linux, macOS and Windows, and for WebAssembly.

## In a CMake project

CMake 3.21 or later fetches a fixed version of LeadingFoil and builds the target `leadingfoil`, a static library unless `BUILD_SHARED_LIBS` is on:

```cmake
include(FetchContent)
FetchContent_Declare(leadingfoil
  URL https://github.com/OpenSourceAWE/LeadingFoil.jl/archive/<tag or commit>.tar.gz
  SOURCE_SUBDIR cpp)
FetchContent_MakeAvailable(leadingfoil)
target_link_libraries(my_target PRIVATE leadingfoil)
```

On its own, `cmake -S cpp -B build` and `cmake --build build` give the library and the example below. LeadingFoil's own test suite builds it as well, to compare it with the Julia package, so `Pkg.test` needs CMake 3.21 and a C++20 compiler; using the Julia package needs neither. A consumer that compiles for one processor can add its `-march` to the target.

## Example

`cpp/example.c` evaluates one profile at several angles of attack in one call:

```@eval
import LeadingFoil, Markdown
Markdown.parse("```c\n" * read(joinpath(pkgdir(LeadingFoil), "cpp", "example.c"), String) * "```")
```

## Functions

The header documents each function. Angles are in degrees, and the results are those of [`coefficients`](@ref), [`pressure_distribution`](@ref) and [`profile_coordinates`](@ref). The load across the canopy is the pressure on the lower face minus that on the upper face.

```@eval
import LeadingFoil, Markdown
Markdown.parse("```c\n" * read(joinpath(pkgdir(LeadingFoil), "cpp", "leadingfoil.h"), String) * "```")
```
