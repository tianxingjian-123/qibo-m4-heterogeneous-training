# Qibo Makefile
# make lib    — 编译 libqibo_ane.dylib
# make test   — 运行 C 层测试
# make verify — 运行全套验证

.PHONY: lib test verify clean

CC = xcrun clang
CFLAGS = -O2 -fobjc-arc -Wall -I ane/include
LDFLAGS = -framework Foundation -framework IOSurface -framework Accelerate -ldl

lib:
	@mkdir -p ane/build
	$(CC) $(CFLAGS) -c -o ane/build/qibo_ane.o ane/src/qibo_ane.m
	$(CC) -dynamiclib -o ane/build/libqibo_ane.dylib ane/build/qibo_ane.o $(LDFLAGS) -install_name @rpath/libqibo_ane.dylib
	@echo "libqibo_ane.dylib built"

test_endurance: lib
	$(CC) -O2 -I ane/include -o ane/build/test_patch_endurance ane/tests/test_patch_endurance.c -L ane/build -lqibo_ane -Wl,-rpath,ane/build
	./ane/build/test_patch_endurance

test: test_endurance
	@echo "C tests complete"

verify: test
	@echo "=== Qibo Validation Suite ==="
	PYTHONPATH=python:$$PWD python3 tests/test_bridge_tax.py
	PYTHONPATH=python:$$PWD python3 tests/test_pipeline_speed_pool.py
	PYTHONPATH=python:$$PWD python3 tests/test_phase10_e2e.py
	@echo "=== All validations passed ==="

clean:
	rm -rf ane/build/*.o ane/build/*.dylib ane/build/test_*
