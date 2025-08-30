# ---------- Toolchain ----------
CXX      ?= g++
STD      := -std=c++20
WARN     := -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Wformat=2
INCDIR   := include

# ---------- MSYS2 absolute Windows paths (work with mingw32-make) ----------
EIGEN_DIR := C:/msys64/ucrt64/include/eigen3
GTEST_INC := C:/msys64/ucrt64/include

# Build CPPFLAGS in correct order
CPPFLAGS := -I $(INCDIR) -I"$(EIGEN_DIR)" -I"$(GTEST_INC)" -MMD -MP

# Keep compile-only flags here; preprocessor flags in CPPFLAGS
COMMON_CXXFLAGS := $(STD) $(WARN)

# ---------- Layout ----------
SRCDIR   := src
BINDIR   := bin
OUT      := $(BINDIR)/app.exe

# Build configuration: debug (default) or release
BUILD    ?= debug

# ---------- Flags by config ----------
ifeq ($(BUILD),debug)
  CXXFLAGS := $(COMMON_CXXFLAGS) -g -O0 -fno-omit-frame-pointer
else ifeq ($(BUILD),release)
  CXXFLAGS := $(COMMON_CXXFLAGS) -O3 -DNDEBUG
else
  $(error Unknown BUILD=$(BUILD), use debug or release)
endif

LDFLAGS  :=
LIBS     := -lgtest -lgtest_main -lpthread

# ---------- Sources/Objects ----------
SRCS   := $(shell find $(SRCDIR) -name "*.cpp" -type f)
OBJDIR := build/$(BUILD)
OBJS   := $(patsubst $(SRCDIR)/%.cpp,$(OBJDIR)/%.o,$(SRCS))
DEPS   := $(OBJS:.o=.d)

# ---------- Tests ----------
TESTDIR := tests
# Recursively find all .cpp files in tests and subdirectories
TESTSRCS := $(shell find $(TESTDIR) -name "*.cpp" -type f)
TESTOBJS := $(patsubst $(TESTDIR)/%.cpp,$(OBJDIR)/tests/%.o,$(TESTSRCS))
TESTDEPS := $(TESTOBJS:.o=.d)

# GoogleTest (installed via MSYS2)
GTEST_LIBS := -lgtest -lgtest_main -lpthread
TEST_BIN   := $(BINDIR)/tests/tests.exe
# Reuse production objects but drop the app's main.o
PROD_OBJS_NO_MAIN := $(filter-out $(OBJDIR)/main.o,$(OBJS))

# ---------- Defaults/phony ----------
.DEFAULT_GOAL := all
.PHONY: all clean rebuild run print-% debug release help test tests

all: $(OUT)

debug:
	$(MAKE) BUILD=debug

release:
	$(MAKE) BUILD=release

# Link
$(OUT): $(OBJS) | $(BINDIR)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)

# Compile (handles subdirectories)
$(OBJDIR)/%.o: $(SRCDIR)/%.cpp | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

# Build all (gtest) tests into one runner
.PHONY: tests
tests: $(TEST_BIN)

# Link the unified test runner
$(TEST_BIN): $(TESTOBJS) $(PROD_OBJS_NO_MAIN) | $(BINDIR)/tests
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS) $(GTEST_LIBS)

# Compile each test .cpp
$(OBJDIR)/tests/%.o: $(TESTDIR)/%.cpp | $(OBJDIR)/tests
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

# Run tests (GoogleTest provides its own main via -lgtest_main)
.PHONY: test
test: tests
	@echo "Running GoogleTest suite..."
	@$(TEST_BIN) --gtest_brief=1

# Dirs
$(BINDIR) $(OBJDIR) $(BINDIR)/tests $(OBJDIR)/tests:
	@mkdir -p $@

# Convenience targets
clean:
	rm -rf build $(BINDIR)

rebuild:
	$(MAKE) clean
	$(MAKE) all BUILD=$(BUILD)

run: $(OUT)
	$(OUT)

# Inspect variables: mingw32-make print-SRCS
print-%:
	@echo $* = $($*)

help:
	@echo "Targets: all debug release run clean rebuild run watch print-% tests test"

# ---------------------------------------------------------------------- 
# Watch mode with watchexec: auto-build & run on source/header changes 
# ---------------------------------------------------------------------- 
.PHONY: watch
watch:
	@if command -v watchexec >/dev/null 2>&1; then \
	  echo "Watching $(SRCDIR) and $(INCDIR) with watchexec... (BUILD=$(BUILD))"; \
	  echo "Test command: mingw32-make -s BUILD=$(BUILD) && $(OUT)"; \
	  chmod +x watch.sh; \
	  watchexec \
	    --watch '$(SRCDIR)' --watch '$(INCDIR)' \
	    --exts cpp,hpp,h,ixx \
	    --ignore '$(BINDIR)/**' --ignore 'build/**' \
	    --debounce 800ms --restart --clear \
	    -- ./watch.sh; \
	else \
	  echo "watchexec not found. Install with: pacman -S mingw-w64-ucrt-x86_64-watchexec"; \
	  exit 1; \
	fi

# Include auto-deps
-include $(DEPS)
-include $(TESTDEPS)