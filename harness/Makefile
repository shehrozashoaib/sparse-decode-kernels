# Common benchmark harness. Builds ./bench from bench.cu + every plugin found by glob:
#     plugins/*/plugin.cu       baselines shipped with the harness (cuBLAS, cuSPARSE, cuSPARSELt, Flash-LLM)
#     ../kernels/*/plugin.cu    candidate kernels (directories starting with '_' are skipped: templates)
# A plugin directory may also contain plugin.mk to append to CFLAGS_H / LIBS_H (the names avoid conda's LDFLAGS env) (extra -I, -l).
# nvcc 12.4 + cuBLAS/cuSPARSE come from the anaconda base install; cuSPARSELt from torch's pip package.
NVCC       ?= nvcc
export NVCC_PREPEND_FLAGS :=   # conda sets -ccbin to its own g++ here; we pick the host compiler ourselves
HOSTCC     ?= -ccbin /usr/bin/g++ -Xcompiler -B/usr/bin # system g++ and ld: conda's toolchain links an old libm that cuSPARSELt rejects
ARCH       ?= sm_89
CUDA_LIB   ?= $(HOME)/anaconda3/targets/x86_64-linux/lib
FLASH_LLM  ?= $(abspath ../../flash_llm)
CUSPARSELT ?= $(HOME)/anaconda3/envs/py312/lib/python3.12/site-packages/nvidia/cusparselt

CFLAGS_H  := $(HOSTCC) -O3 -std=c++17 -arch=$(ARCH) -lineinfo -I$(abspath .) -I$(FLASH_LLM)
LIBS_H    := -L$(CUDA_LIB) -lcublas -lcusparse -Xlinker -rpath=$(CUDA_LIB)

PLUGINS := $(wildcard plugins/*/plugin.cu) $(filter-out ../kernels/_%,$(wildcard ../kernels/*/plugin.cu))
ifeq ($(wildcard $(CUSPARSELT)/include/cusparseLt.h),)
  PLUGINS := $(filter-out plugins/cusparselt_24/plugin.cu,$(PLUGINS))
  $(info cuSPARSELt not found under $(CUSPARSELT): skipping plugins/cusparselt_24)
else
  CFLAGS_H += -I$(CUSPARSELT)/include
  LIBS_H   += -L$(CUSPARSELT)/lib -l:libcusparseLt.so.0 -Xlinker -rpath=$(CUSPARSELT)/lib
endif
-include $(wildcard plugins/*/plugin.mk ../kernels/*/plugin.mk)

obj_of = build/$(subst /,_,$(subst ../,,$(1:.cu=.o)))
OBJS := build/bench.o $(foreach p,$(PLUGINS),$(call obj_of,$(p)))

# build/plugins.list changes whenever the set of plugin directories changes, forcing a relink.
_ := $(shell mkdir -p build; echo "$(PLUGINS)" | cmp -s - build/plugins.list || echo "$(PLUGINS)" > build/plugins.list)

bench: $(OBJS) build/plugins.list
	$(NVCC) $(CFLAGS_H) -o $@ $(OBJS) $(LIBS_H)

build/bench.o: bench.cu plugin.h | build
	$(NVCC) $(CFLAGS_H) -c -o $@ $<

define PLUGIN_RULE
$(call obj_of,$(1)): $(1) plugin.h $(wildcard $(dir $(1))*.h $(dir $(1))*.cuh) $(FLASH_LLM)/kernels.cuh $(FLASH_LLM)/formats.h | build
	$(NVCC) $(CFLAGS_H) -c -o $$@ $$<
endef
$(foreach p,$(PLUGINS),$(eval $(call PLUGIN_RULE,$(p))))

build:
	mkdir -p build

list:
	@echo $(PLUGINS)

clean:
	rm -rf build bench

.PHONY: list clean
