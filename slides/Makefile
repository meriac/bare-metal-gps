# The slides' larger examples: the FPGA downmixer of slide 32, and the
# recording of every GNSS on L1 of slides 33 to 35. Run make here, in slides/:
#
#   make depend     install every Ubuntu package that is missing, with sudo
#                   apt: the tools to build with, the libraries of zesdr-play
#                   and gnss-sdr, Verilator and GTKWave
#   make venv       fill the repository's ../.venv: ZeSDR-gateware, cloned into
#                   ZeSDR-gateware/ here at the commit the example was written
#                   for, with its Migen, LiteX and NumPy; and from the
#                   submodule ../ZeSDR its Python tools and zesdr-play
#
# The FPGA example:
#   make migen      run the circuit in Migen's simulator and compare
#                   every sample with the model's; writes build/migen.vcd
#   make verilator  run the circuit's Verilog in Verilator and
#                   compare the same way; writes build/verilator.vcd
#   make gtkwave    show both files in GTKWave, a window each, with the eight
#                   signals of the downmixer (gtkwave-migen, gtkwave-verilator: one)
#   make clean      remove build/ and the clone of ZeSDR-gateware
#
# The recording of every GNSS on L1, slides 33 to 35, set up by gnss-l1.toml:
#   make record       record every GNSS on L1 from a ZeSDR board for one
#                     minute, 11 GB, into takes/gnss-l1; the board only
#                     receives, with the antenna on RX1
#   make waterfall    draw the recording: takes/gnss-l1.png
#   make gnss-decode  decode it with gnss-sdr into satellites and a position
#   make gnss-sdr     once, before the first decode: download gnss-sdr and the
#                     parts of GNU Radio it needs, build them into ../.venv
#
# The scan of all GNSS bands, slides 36 and 37:
#   make allband      scan every GNSS band, L5 to L1, for three seconds, and
#                     draw it: takes/allband.png
#
#   BOARD=ADDRESS          the board to record from, 10.250.0.23 if not given
#   RECORDING=takes/NAME   another recording than takes/gnss-l1, for the first
#                          three, or than takes/allband
#
# slide15-run.py and slide17-run.py need none of this: README.md says how to
# run them.

.PHONY: help depend venv migen verilator gtkwave gtkwave-migen gtkwave-verilator \
        record waterfall allband gnss-sdr gnss-decode clean

help:
	@sed -n '/^# The FPGA example:\|^# The recording of/s/^# //p; s/^#   /  /p' $(MAKEFILE_LIST)

# ---- the Ubuntu packages ----------------------------------------------------

# git, make and g++ are the tools to build with: make venv clones with git,
# pip takes Migen from its repository, and Verilator compiles with g++.
# bzip2 unpacks the gateware's release, and python3 with venv makes the
# environment. Verilator and GTKWave run and show the simulations.
PACKAGES := git make g++ bzip2 python3 python3-venv verilator gtkwave

# zesdr-play is built with Boost, OpenSSL and Protocol Buffers.
PACKAGES += libboost-dev libssl-dev libprotobuf-dev protobuf-compiler

# gnss-sdr and the parts of GNU Radio that it stands on, both built from their
# source, which curl fetches. gnuradio-dev is left out on purpose: it would
# bring GNU Radio's desktop, with Qt, Python and drivers for other radios.
GNSS_SDR_PACKAGES := curl cmake cpp g++ make pkgconf python3-mako \
                     libboost-dev libboost-chrono-dev libboost-date-time-dev \
                     libboost-program-options-dev libboost-regex-dev \
                     libboost-serialization-dev libboost-thread-dev \
                     libvolk-dev libfftw3-dev libgmp-dev libspdlog-dev libfmt-dev \
                     libabsl-dev libarmadillo-dev libblas-dev liblapack-dev \
                     libmatio-dev libpugixml-dev libprotobuf-dev \
                     protobuf-compiler libssl-dev
PACKAGES := $(sort $(PACKAGES) $(GNSS_SDR_PACKAGES))

# dpkg-query tells the installed packages; empty on a computer without it.
DPKG_QUERY := $(shell command -v dpkg-query 2>/dev/null)
MISSING     = $(strip $(foreach p,$(PACKAGES),$(if $(filter installed,\
              $(shell dpkg-query -W -f='$${Status}\n' $(p) 2>/dev/null)),,$(p))))

# The missing packages, installed by apt as root for the person who runs it:
# sudo asks for their password. On a computer without apt it names the
# packages and stops.
depend:
	$(if $(DPKG_QUERY),$(if $(MISSING),sudo apt install --no-install-recommends $(APT_FLAGS) $(MISSING),@echo "every Ubuntu package of the examples is installed"),@echo "no dpkg-query: install these by hand: $(PACKAGES)" >&2; exit 1)

# ---- ZeSDR-gateware and the Python environment ------------------------------

# The circuit itself is ZeSDR-gateware's. make venv clones it here, pinned to
# the commit that slide32-circuit.py quotes, so that the example keeps working
# when the gateware moves on. After a change of the commit: make clean venv.
# GATEWARE=PATH names another checkout, which is then used as it is.
GATEWARE_URL    := https://github.com/ZeSDR/ZeSDR-gateware
GATEWARE_COMMIT := 344e17a6c6f022f4a67476184cfcf12518b13c84
CLONE           := $(CURDIR)/ZeSDR-gateware
GATEWARE        ?= $(CLONE)
export GATEWARE

# The repository's own environment, one folder up, which gnss-acq uses too.
# It is made if it is missing.
VENV   ?= $(abspath ../.venv)
PYTHON ?= $(VENV)/bin/python

# Installed once, and again when the gateware names other versions.
INSTALLED := $(VENV)/.gateware-installed

# ZeSDR is a submodule: git records which commit of it belongs here. The mark
# carries that commit's number, so that make venv installs again when the
# submodule moves on.
ZESDR           := $(abspath ../ZeSDR)
ZESDR_COMMIT    := $(word 2,$(shell git ls-files -s $(ZESDR)))
ZESDR_INSTALLED := $(VENV)/.zesdr-installed-$(ZESDR_COMMIT)

venv: $(INSTALLED) $(ZESDR_INSTALLED)

# That one commit is fetched, without the history before it. The files only
# appear with the last step, so a download that broke off is simply repeated.
$(CLONE)/requirements.txt:
	git init -q $(CLONE)
	git -C $(CLONE) fetch -q --depth 1 $(GATEWARE_URL) $(GATEWARE_COMMIT)
	git -C $(CLONE) checkout -q --detach $(GATEWARE_COMMIT)

$(INSTALLED): $(GATEWARE)/requirements.txt
	test -d $(VENV) || python3 -m venv $(VENV)
	$(VENV)/bin/pip install -q -r $(GATEWARE)/requirements.txt
	@touch $@

# The submodule, and the two of its own that its Python tools and zesdr-play
# need. They are missing after a clone without --recurse-submodules.
$(ZESDR)/Makefile $(ZESDR)/target/zynq-boot/requirements.txt \
$(ZESDR)/tools/zesdr-play/3rdparty/tomlplusplus/include &:
	git -C .. submodule update --init --depth 1 ZeSDR
	git -C $(ZESDR) submodule update --init --depth 1 target/zynq-boot \
	    tools/zesdr-play/3rdparty/tomlplusplus

# The version of the gateware's release, downloaded once from zesdr.org: it
# describes the packets that the radio sends, and ZeSDR's tools are built from
# that description.
RELEASE         := 0.1
RELEASE_PATH    := $(ZESDR)/cache/gateware
RELEASE_ARCHIVE := $(RELEASE_PATH)/zesdr-gateware-antsdr_e200-$(RELEASE).tar.bz2

# How many files are compiled at once: one for each processor core.
JOBS ?= $(shell nproc)

# ZeSDR's own Makefile, told to use our environment.
ZESDR_MAKE := $(MAKE) --no-print-directory -C $(ZESDR) VENV=$(VENV)

# ZeSDR's make venv installs its Python tools, waterfall.py among them, and
# its make zesdr-play builds the recorder. Both land in $(VENV)/bin.
$(ZESDR_INSTALLED): $(INSTALLED) | $(ZESDR)/Makefile $(ZESDR)/target/zynq-boot/requirements.txt \
                    $(ZESDR)/tools/zesdr-play/3rdparty/tomlplusplus/include
	test -f $(RELEASE_ARCHIVE) || $(ZESDR_MAKE) gateware-download VERSION=$(RELEASE)
	$(ZESDR_MAKE) venv VERSION=$(RELEASE) ZESDR_RELEASE_PATH=$(RELEASE_PATH)
	$(ZESDR_MAKE) -j$(JOBS) zesdr-play VERSION=$(RELEASE) ZESDR_RELEASE_PATH=$(RELEASE_PATH)
	rm -f $(VENV)/.zesdr-installed-*
	@touch $@

# ---- the two simulations ----------------------------------------------------

# Both tests end with the same run for GTKWave: an AM station and a second
# carrier through the downmixer as designed and through one with a bug, with
# every signal at every clock in a .vcd file.
#
# The environment also holds ZeSDR's Python tools, which bring a smaller
# package of the name bitqan, without the circuits. PYTHONPATH puts
# ZeSDR-gateware's in front of it.
migen verilator: export PYTHONPATH := $(GATEWARE)

migen: $(INSTALLED)
	@mkdir -p build
	$(PYTHON) downmixer-test.py --vcd build/migen.vcd

verilator: $(INSTALLED)
	@mkdir -p build
	$(PYTHON) downmixer-verilator.py --vcd build/verilator.vcd

# ---- GTKWave ----------------------------------------------------------------

# A file that is missing is made by its test. One that is there is shown as
# it is: `make migen` or `make verilator` writes it again.
build/%.vcd:
	$(MAKE) $*

# The views gtkwave-migen.gtkw and gtkwave-verilator.gtkw pick the signals, name
# and colour them. The options: no list of all signals at the left, and larger
# letters than GTKWave's own.
GTKWAVE := gtkwave --rcvar 'hide_sst on' \
           --rcvar 'fontname_signals Monospace 10' --rcvar 'fontname_waves Monospace 10'

gtkwave-migen: build/migen.vcd
	$(GTKWAVE) build/migen.vcd gtkwave-migen.gtkw

gtkwave-verilator: build/verilator.vcd
	$(GTKWAVE) build/verilator.vcd gtkwave-verilator.gtkw

# Two windows side by side, to compare. make waits until both are closed.
gtkwave: build/migen.vcd build/verilator.vcd
	$(GTKWAVE) build/migen.vcd gtkwave-migen.gtkw & \
	$(GTKWAVE) build/verilator.vcd gtkwave-verilator.gtkw; \
	wait

# ---- the recording ----------------------------------------------------------

BOARD     ?= 10.250.0.23
RECORDING ?= takes/gnss-l1
SETTINGS  ?= gnss-l1.toml

# A recording is large and can't be had twice, so one that is there is never
# written over.
record: $(ZESDR_INSTALLED)
	@test ! -e $(RECORDING).json || { echo "$(RECORDING) is already there: delete it, or name another with RECORDING=takes/NAME" >&2; exit 1; }
	@mkdir -p $(dir $(RECORDING))
	$(VENV)/bin/zesdr-play -d $(BOARD) -c $(SETTINGS) -p $(RECORDING)

waterfall: $(ZESDR_INSTALLED)
	$(PYTHON) $(VENV)/bin/waterfall.py -p $(RECORDING)

# The GNSS bands reach from 1164 to 1610 MHz, far more than the radio takes in
# at once. So ZeSDR tunes to one piece after the other, and its FPGA computes
# the spectra. That's for looking only: there are no samples to decode. The
# settings come with ZeSDR, and zesdr-play finds them by their name.
allband: RECORDING = takes/allband
allband: SETTINGS = spectrumengine-gnss.toml
allband: record
	$(PYTHON) $(VENV)/bin/waterfall.py -p $(RECORDING)

# ---- gnss-sdr ---------------------------------------------------------------

# gnss-sdr is an open-source GNSS receiver, and only the decode of slide 34
# needs it. Its building blocks are GNU Radio's, but it uses only six of GNU
# Radio's many parts. So just those six are built here first, without Python
# or a desktop: about a minute. They go into $(VENV)/gnuradio, for gnss-sdr
# alone.
GNURADIO_VERSION := 3.10.12.0
GNURADIO_URL     := https://github.com/gnuradio/gnuradio/archive/refs/tags/v$(GNURADIO_VERSION).tar.gz
GNURADIO_SHA256  := fe78ad9f74c8ebf93d5c8ad6fa2c13236af330f3c67149d91a0647b3dc6f3958
GNURADIO         := $(VENV)/gnuradio
GNURADIO_BUILD   := $(CURDIR)/build/gnuradio
GNURADIO_DONE    := $(GNURADIO)/.installed-$(GNURADIO_VERSION)

# The parts: the runtime with its messages (pmt), blocks, FFT, filters and
# analog, which the filters' part shares code with.
GNURADIO_OPTIONS := -DENABLE_DEFAULT=OFF -DENABLE_GNURADIO_RUNTIME=ON \
                    -DENABLE_GR_BLOCKS=ON -DENABLE_GR_FFT=ON \
                    -DENABLE_GR_FILTER=ON -DENABLE_GR_ANALOG=ON \
                    -DENABLE_PYTHON=OFF -DENABLE_CTRLPORT_THRIFT=OFF \
                    -DENABLE_TESTING=OFF -DENABLE_EXAMPLES=OFF

# The download is checked against its SHA-256 before it is unpacked. Boost no
# longer has a library named system, which this version still asks for and
# doesn't need: sed takes it off the two lists.
$(GNURADIO_DONE):
	@mkdir -p $(GNURADIO_BUILD)
	curl -fsSL -o $(GNURADIO_BUILD)/source.tar.gz $(GNURADIO_URL)
	echo "$(GNURADIO_SHA256)  $(GNURADIO_BUILD)/source.tar.gz" | sha256sum -c -
	tar -xzf $(GNURADIO_BUILD)/source.tar.gz -C $(GNURADIO_BUILD)
	sed -i '/^set(BOOST_REQUIRED_COMPONENTS/s/ system / /' \
	    $(GNURADIO_BUILD)/gnuradio-$(GNURADIO_VERSION)/cmake/Modules/GrBoost.cmake \
	    $(GNURADIO_BUILD)/gnuradio-$(GNURADIO_VERSION)/cmake/Modules/GnuradioConfig.cmake.in
	cmake -S $(GNURADIO_BUILD)/gnuradio-$(GNURADIO_VERSION) -B $(GNURADIO_BUILD)/build \
	    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$(GNURADIO) $(GNURADIO_OPTIONS) \
	    > $(GNURADIO_BUILD)/cmake.log 2>&1 || { tail -30 $(GNURADIO_BUILD)/cmake.log >&2; exit 1; }
	$(MAKE) -C $(GNURADIO_BUILD)/build -j$(JOBS) install > $(GNURADIO_BUILD)/build.log 2>&1 || \
	    { tail -30 $(GNURADIO_BUILD)/build.log >&2; exit 1; }
	@touch $@

# ZeSDR's Makefile downloads gnss-sdr's source, checks it and builds it. The
# two paths lead its CMake to our GNU Radio, and PACKAGES tells it what to
# expect in place of gnuradio-dev.
gnss-sdr: export CMAKE_PREFIX_PATH := $(GNURADIO)
gnss-sdr: export PKG_CONFIG_PATH := $(GNURADIO)/lib/pkgconfig
gnss-sdr: $(ZESDR_INSTALLED) $(GNURADIO_DONE)
	$(ZESDR_MAKE) gnss-sdr PACKAGES="$(GNSS_SDR_PACKAGES)"

# gnss-sdr.conf holds its settings: ZeSDR's, with a few of ours on top. The
# results, the antenna's position among them, go into the folder
# $(RECORDING).gnss-sdr.
gnss-decode:
	@$(ZESDR_MAKE) gnss-sdr-decode RECORDING=$(abspath $(RECORDING)) CONF=$(CURDIR)/gnss-sdr.conf

# ---- clean ------------------------------------------------------------------

# The environment stays: it is the repository's, not these examples' alone, and
# it uses ../ZeSDR. The recordings in takes/ stay too.
clean:
	rm -rf build ZeSDR-gateware
