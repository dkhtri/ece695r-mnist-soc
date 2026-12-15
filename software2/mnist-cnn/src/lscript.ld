/******************************************************************************
* Copyright (C) 2023 Advanced Micro Devices, Inc. All Rights Reserved.
* SPDX-License-Identifier: MIT
******************************************************************************/

_STACK_SIZE = DEFINED(_STACK_SIZE) ? _STACK_SIZE : 0x10000;
_HEAP_SIZE = DEFINED(_HEAP_SIZE) ? _HEAP_SIZE : 0x1000000;

MEMORY
{
	mig_0 : ORIGIN = 0x80000000, LENGTH = 0x8000000
	lmb_bram_0 : ORIGIN = 0x50, LENGTH = 0x3fb0
}

/* Specify the default entry point to the program */

ENTRY(_start)

/* Define the sections, and where they are mapped in memory */

/*
 * ECE695R: build the model and the test set into the program.
 *
 * There is no filesystem on the board, so the two data files are linked into
 * the executable. ld will read a file as raw bytes when the input format is
 * set to "binary", so the format is switched, the files are named, and the
 * format is switched back before the real object files are read. ld finds
 * them because Vitis passes -L<this directory> when it links.
 *
 * The .data_files section below places them and defines the symbols that
 * ece695r_files.h declares.
 *
 * If you ever regenerate this linker script from the hardware description,
 * you will lose both this block and that section, and the symptom is
 * confusing: kan_file and kan_file_end end up at the same address, so
 * kan_file_size is zero and the model looks corrupt rather than missing.
 */
TARGET(binary)
INPUT(mnist-cnn.kan)
INPUT(mnist-test-100.knd)
TARGET(elf32-microblazeel)

SECTIONS
{
.vectors.reset 0x0 : {
   KEEP (*(.vectors.reset))
}

.vectors.sw_exception 0x8 : {
   KEEP (*(.vectors.sw_exception))
}

.vectors.interrupt 0x10 : {
   KEEP (*(.vectors.interrupt))
}

.vectors.hw_exception 0x20 : {
   KEEP (*(.vectors.hw_exception))
}

.text : {
   *(.text)
   *(.text.*)
   *(.gnu.linkonce.t.*)
   *(.note.gnu.build-id)
} > mig_0

.init : {
   KEEP (*(.init))
} > mig_0

.fini : {
   KEEP (*(.fini))
} > mig_0

.ctors : {
   __CTOR_LIST__ = .;
   ___CTORS_LIST___ = .;
   KEEP (*crtbegin.o(.ctors))
   KEEP (*(EXCLUDE_FILE(*crtend.o) .ctors))
   KEEP (*(SORT(.ctors.*)))
   KEEP (*(.ctors))
   __CTOR_END__ = .;
   ___CTORS_END___ = .;
} > mig_0

.dtors : {
   __DTOR_LIST__ = .;
   ___DTORS_LIST___ = .;
   KEEP (*crtbegin.o(.dtors))
   KEEP (*(EXCLUDE_FILE(*crtend.o) .dtors))
   KEEP (*(SORT(.dtors.*)))
   KEEP (*(.dtors))
   PROVIDE(__DTOR_END__ = .);
   PROVIDE(___DTORS_END___ = .);
} > mig_0

.drvcfg_sec : {
    . = ALIGN(8);
     __drvcfgsecdata_start = .;
    KEEP (*(.drvcfg_sec))
    __drvcfgsecdata_end = .;
    __drvcfgsecdata_size = __drvcfgsecdata_end - __drvcfgsecdata_start;
} > mig_0

.rodata : {
   __rodata_start = .;
   *(.rodata)
   *(.rodata.*)
   *(.gnu.linkonce.r.*)
   __rodata_end = .;
} > mig_0

.sdata2 : {
   . = ALIGN(8);
   __sdata2_start = .;
   *(.sdata2)
   *(.sdata2.*)
   *(.gnu.linkonce.s2.*)
   . = ALIGN(8);
   __sdata2_end = .;
} > mig_0

.sbss2 : {
   __sbss2_start = .;
   *(.sbss2)
   *(.sbss2.*)
   *(.gnu.linkonce.sb2.*)
   __sbss2_end = .;
} > mig_0


/* ECE695R: linked-in model and test data. ALIGN(4) is for the model; the .knd is text.
   KEEP is required: nothing references these sections, so --gc-sections
   (which Vitis passes) discards them otherwise. */
.data_files : {
   . = ALIGN(4);
   kan_file = .;
   KEEP(mnist-cnn.kan(.data))
   kan_file_end = .;
   . = ALIGN(4);
   knd_file = .;
   KEEP(mnist-test-100.knd(.data))
   knd_file_end = .;
   . = ALIGN(4);
} > mig_0

.data : {
   . = ALIGN(4);
   __data_start = .;
   *(.data)
   *(.data.*)
   *(.gnu.linkonce.d.*)
   __data_end = .;
} > mig_0

.got : {
   *(.got)
} > mig_0

.got1 : {
   *(.got1)
} > mig_0

.got2 : {
   *(.got2)
} > mig_0

.eh_frame : {
   *(.eh_frame)
} > mig_0

.jcr : {
   *(.jcr)
} > mig_0

.gcc_except_table : {
   *(.gcc_except_table)
} > mig_0

.sdata : {
   . = ALIGN(8);
   __sdata_start = .;
   *(.sdata)
   *(.sdata.*)
   *(.gnu.linkonce.s.*)
   __sdata_end = .;
} > mig_0

.sbss (NOLOAD) : {
   . = ALIGN(4);
   __sbss_start = .;
   *(.sbss)
   *(.sbss.*)
   *(.gnu.linkonce.sb.*)
   . = ALIGN(8);
   __sbss_end = .;
} > mig_0

.tdata : {
   __tdata_start = .;
   *(.tdata)
   *(.tdata.*)
   *(.gnu.linkonce.td.*)
   __tdata_end = .;
} > mig_0

.tbss : {
   __tbss_start = .;
   *(.tbss)
   *(.tbss.*)
   *(.gnu.linkonce.tb.*)
   __tbss_end = .;
} > mig_0

.bss (NOLOAD) : {
   . = ALIGN(4);
   __bss_start = .;
   *(.bss)
   *(.bss.*)
   *(.gnu.linkonce.b.*)
   *(COMMON)
   . = ALIGN(4);
   __bss_end = .;
} > mig_0

_SDA_BASE_ = __sdata_start + ((__sbss_end - __sdata_start) / 2 );

_SDA2_BASE_ = __sdata2_start + ((__sbss2_end - __sdata2_start) / 2 );



/* Generate Stack and Heap definitions */

.heap (NOLOAD) : {
   . = ALIGN(8);
   _heap = .;
   _heap_start = .;
   . += _HEAP_SIZE;
   _heap_end = .;
} > mig_0

.stack (NOLOAD) : {
   _stack_end = .;
   . += _STACK_SIZE;
   . = ALIGN(8);
   _stack = .;
   __stack = _stack;
} > mig_0

_end = .;
}
