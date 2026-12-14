//Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
//Copyright 2022-2023 Advanced Micro Devices, Inc. All Rights Reserved.
//--------------------------------------------------------------------------------
//Tool Version: Vivado v.2023.2 (lin64) Build 4029153 Fri Oct 13 20:13:54 MDT 2023
//Date        : Fri Sep 18 15:48:55 2026
//Command     : generate_target system_wrapper.bd
//Design      : system_wrapper
//Purpose     : IP block netlist
//--------------------------------------------------------------------------------
`timescale 1 ps / 1 ps

module system_wrapper (
  input  wire        CLK_100MHZ,
  output wire [12:0] ddr3_addr,
  output wire [2:0]  ddr3_ba,
  output wire        ddr3_cas_n,
  output wire [0:0]  ddr3_ck_n,
  output wire [0:0]  ddr3_ck_p,
  output wire [0:0]  ddr3_cke,
  output wire [1:0]  ddr3_dm,
  inout  wire [15:0] ddr3_dq,
  inout  wire [1:0]  ddr3_dqs_n,
  inout  wire [1:0]  ddr3_dqs_p,
  output wire [0:0]  ddr3_odt,
  output wire        ddr3_ras_n,
  output wire        ddr3_reset_n,
  output wire        ddr3_we_n,
  input  wire        sys_rst,
  output wire        UART_RXD,
  input  wire        UART_TXD,
  input  wire [15:1] SW,
  input  wire [3:0]  BTN,
  output wire [15:0] LED,
  output wire        HDMI_CLK_P,
  output wire        HDMI_CLK_N,
  output wire        HDMI_D0_P,
  output wire        HDMI_D0_N,
  output wire        HDMI_D1_P,
  output wire        HDMI_D1_N,
  output wire        HDMI_D2_P,
  output wire        HDMI_D2_N
);

  system system_i (
    .CLK_100MHZ(CLK_100MHZ),
    .ddr3_addr(ddr3_addr),
    .ddr3_ba(ddr3_ba),
    .ddr3_cas_n(ddr3_cas_n),
    .ddr3_ck_n(ddr3_ck_n),
    .ddr3_ck_p(ddr3_ck_p),
    .ddr3_cke(ddr3_cke),
    .ddr3_dm(ddr3_dm),
    .ddr3_dq(ddr3_dq),
    .ddr3_dqs_n(ddr3_dqs_n),
    .ddr3_dqs_p(ddr3_dqs_p),
    .ddr3_odt(ddr3_odt),
    .ddr3_ras_n(ddr3_ras_n),
    .ddr3_reset_n(ddr3_reset_n),
    .ddr3_we_n(ddr3_we_n),
    .sys_rst(sys_rst),

    // Crossed on purpose: the board's pin names are written from the FTDI
    // chip's point of view, not the FPGA's, so its TXD is our receive line.
    .uart_rxd(UART_TXD),
    .uart_txd(UART_RXD),

    // SW[0] shares pin G1 with sys_rst, so there is no switch behind it. Tying
    // the bit low keeps bit i lined up with the switch labelled i on the board.
    .gpio_in_tri_i({BTN, SW, 1'b0}),
    .gpio_out_tri_o(LED),
    
    // HDMI connections
    .hdmi_tx_0_tmds_clk_p(HDMI_CLK_P),
    .hdmi_tx_0_tmds_clk_n(HDMI_CLK_N),
    .hdmi_tx_0_tmds_data_p({HDMI_D2_P, HDMI_D1_P, HDMI_D0_P}),
    .hdmi_tx_0_tmds_data_n({HDMI_D2_N, HDMI_D1_N, HDMI_D0_N})

  );

endmodule