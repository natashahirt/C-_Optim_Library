#!/bin/bash
echo "⚡ SYSTEM: Source code modified"
mingw32-make -s BUILD=debug
echo "🔵 COMPILER: Build successful"
echo "🟢 EXECUTOR: Running program..."
echo
./bin/app.exe
echo
echo "🔴 SYSTEM: Program terminated"
