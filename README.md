Note to self!

To build the project using the makefile click CMD + SHIFT + B and select Build(Makefile, MSYS UCRT64)
You can also use the bash (make sure bash is running in the terminal) and type in mingw32-make

* mingw32-make clean : remove all the build and bin directories (follow with mingw32-make to get them back)
* mingw32-make watch : automatically detect changes in ./src and ./include to .cpp and .hpp files, build and run
* mingw32-make test : build and run tests
* mingw32-make tests : only build tests
* ./bin/tests/test_functions_test : only run a specific test

To debug a file (make sure to add breakpoints else there's no point) press F5. Continue pressing F5 to proceed through the breakpoints.
