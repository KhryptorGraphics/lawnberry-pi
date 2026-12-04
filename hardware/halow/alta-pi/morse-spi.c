/*
 * Copyright 2017-2023 Morse Micro
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 */

#include <linux/module.h>
#include <linux/slab.h>
#include <linux/of.h>
#include <linux/of_device.h>
#include <linux/crc7.h>
#include <linux/mmc/sdio.h>	/* for SD_IO_XX commands */
#include <linux/crc-itu-t.h>
#include <linux/spi/spi.h>
#include <linux/gpio.h>

#include "morse.h"
#include "debug.h"
#include "bus.h"
#include "mac.h"
#include "firmware.h"
#include "of.h"
#include "crc16_xmodem.h"
#include "mem_access.h"
#include "ps.h"
#include "sysfs.h"

#ifdef CONFIG_MORSE_USER_ACCESS
#include "uaccess.h"
#endif

#define MORSE_SPI_DBG(_m, _f, _a...)		morse_dbg(FEATURE_ID_SPI, _m, _f, ##_a)
#define MORSE_SPI_INFO(_m, _f, _a...)		morse_info(FEATURE_ID_SPI, _m, _f, ##_a)
#define MORSE_SPI_WARN(_m, _f, _a...)		morse_warn(FEATURE_ID_SPI, _m, _f, ##_a)
#define MORSE_SPI_ERR(_m, _f, _a...)		morse_err(FEATURE_ID_SPI, _m, _f, ##_a)

struct morse_spi {
	bool enabled;
	u32 bulk_addr_base;
	u32 register_addr_base;
	struct spi_device *spi;

	/* Memory for command/response transfers */
	u8 *data;

	/* for bulk data transfers */
	struct spi_transfer t;
	struct spi_message m;

	/* protects concurrent access */
	struct mutex lock;

	/* for claim and release bus */
	struct mutex bus_lock;

	/* Num of bytes to insert between reads and writes, depending on frequency */
	u16 inter_block_delay_bytes;
	/* Maximum number of blks to write per SPI transaction */
	u8 max_block_count;
	/* Bounce buffer: one block, for reading byte-mode tails in block mode */
	u8 tail_buf[512];	/* == MMC_SPI_BLOCKSIZE */
};

#ifdef CONFIG_MORSE_USER_ACCESS
struct uaccess *morse_spi_uaccess;
#endif

#define MORSE_SPI_DEVICE(dev, cfg) \
	.name = dev, \
	.driver_data = (kernel_ulong_t)&(cfg)

/*
 * SDIO Card Common Control Register Flags, per SDIO Specification Version 4.10 Part E1 Section 6.9.
 */

#define SDIO_CCCR_IEN_ADDR		(0x04u)
#define SDIO_CCCR_IEN_IENM		(1u)
#define SDIO_CCCR_IEN_IEN1		BIT(1)

#define SDIO_CCCR_BIC_ADDR		(0x07u)
#define SDIO_CCCR_BIC_ECSI		BIT(5)

/* Definitions for commands supported by Morse Chip
 * @SD_IO_MORSE_INIT: Morse Init with response
 * @SDIO_CMD0:  Reset
 */
#define SD_IO_RESET			(0)
#define SD_IO_MORSE_INIT		(63)

/*
 * Local protocol constants, internal to data block protocols.
 */

/* Response tokens used to ack each block written: */
#define SPI_MMC_RESPONSE_CODE(x)	((x) & 0x1f)
#define SPI_RESPONSE_ACCEPTED		((2 << 1) | 1)
#define SPI_RESPONSE_CRC_ERR		((5 << 1) | 1)
#define SPI_RESPONSE_WRITE_ERR		((6 << 1) | 1)

/** Single block r/w, multiblock read */
#define SPI_TOKEN_SINGLE		(0xfe)
/** Multiblock write */
#define SPI_TOKEN_MULTI_WRITE		(0xfc)
/** Maximum number of bytes to search for block start */
#define SPI_TOKEN_COUNT			(4)
/** Maximum number of bytes to search for R1 response */
#define SPI_R1_COUNT			(4)
/** Maximum number of bytes to search for data block ACK */
#define SPI_DATA_ACK_COUNT		(4)

/* Size of the buffer required for SPI commands without data blocks (e.g. CMD0, CMD52) */
#ifdef CONFIG_MORSE_SPI_RK3288
/* Some Rockchip devices are sometimes slow to put the response on the MISO line */
/* TODO check if this is still the case with JTAG issues resolved. */
#define SPI_COMMAND_BUF_SIZE		(30)
#else
#define SPI_COMMAND_BUF_SIZE		(20)
#endif
#define SPI_COMMAND_SIZE		(7)
#define SPI_RESP_OFFSET			(SPI_COMMAND_SIZE + 1)

#define SPI_SDIO_FUNC_0			(0)
#define SPI_SDIO_FUNC_1			(1)
#define SPI_SDIO_FUNC_2			(2)

#define MMC_SPI_BLOCKSIZE		(512)

#define MM610X_BUF_SIZE			(8 * 1024U)

/* Booting the chip with an external (slower) clock requires the transfer of extra bytes (0xFF)
 * during write operations. This will clock the SDIO/SPI hardware for a longer duration,
 * giving the chip more time to process and respond to CMDs.
 *
 * Derived using a 50 MHz bus speed, and 32 kHz external crystal oscillator.
 */
#define XTAL_TRANSFER_DELAY_BYTES	(4 * 1024U)

/* SW-5611:
 *
 * The value of SPI_MAX_TRANSACTION_SIZE was increased from 4096 to 8192
 * This will reduce the overhead of inter transaction delay to increase throughput
 *
 */
/** Maximum number of bytes per RPi SPI transaction */
#define SPI_MAX_TRANSACTION_SIZE	(8192)
/** Maximum number of bytes per SPI read/write */
#define SPI_MAX_TRANSFER_SIZE		(64 * 1024)

#define MAX_SUPPORTED_SPI_CLK_SPEED	(50000000)
#define SPI_CLK_PERIOD_NANO_S(clk_mhz)	(1000000000 / (clk_mhz))

#define SPI_DEFAULT_INTER_BLOCK_DELAY_NANO_S	(40000)

/* Value to indicate that the base address for bulk/register read/writes has yet to be set */
#define MORSE_SPI_BASE_ADDR_UNSET 0xFFFFFFFF

#ifdef CONFIG_MORSE_SPI_RK3288
static const bool is_rk3288 = true;
#else
static const bool is_rk3288;
#endif

/* SPI clock speed - to override the value provided by the device tree */
static uint spi_clock_speed;
module_param(spi_clock_speed, uint, 0644);
MODULE_PARM_DESC(spi_clock_speed, "SPI clock speed in Hz");

/* SPI inter block delay */
static uint spi_inter_block_delay_bytes;
module_param(spi_inter_block_delay_bytes, uint, 0644);
MODULE_PARM_DESC(spi_inter_block_delay_bytes, "SPI inter block delay in number of bytes");

/*
 * Status bytes appended to CMD53 writes to the chip, to give the chip enough clock cycles to
 * emit the response token. May need to be increased when using old (4.x) kernels.
 */
static uint spi_post_write_status_bytes = 4;
module_param(spi_post_write_status_bytes, uint, 0644);
MODULE_PARM_DESC(spi_post_write_status_bytes,
		 "Status bytes appended after a byte-mode CMD53 write");

/* MESON_SPICC_PATCH: fixed bit offset of the chip's reply; -1 = measure on the first reply */
static int spi_rx_lshift_bits = -1;
module_param(spi_rx_lshift_bits, int, 0444);
MODULE_PARM_DESC(spi_rx_lshift_bits, "Shift received SPI data left by N bits (0-7), -1 = auto");
static u8 spi_rx_shift_active;
static uint spi_dump_init;
module_param(spi_dump_init, uint, 0644);
MODULE_PARM_DESC(spi_dump_init, "Hex-dump the next N command replies (debug)");

/* Extra clocked bytes after a short CMD53 read, for a slow data token (rk3288 uses 100) */
static uint spi_short_read_extra_bytes = 64;
module_param(spi_short_read_extra_bytes, uint, 0644);
MODULE_PARM_DESC(spi_short_read_extra_bytes, "Extra bytes clocked after short CMD53 reads");

static uint spi_fail_dumps = 8;
module_param(spi_fail_dumps, uint, 0644);
MODULE_PARM_DESC(spi_fail_dumps, "Hex-dump the next N buffers with a missing data token (debug)");

static uint spi_reg_read_retries = 4;
static uint spi_dm_read_retries = 4;
module_param(spi_dm_read_retries, uint, 0644);
MODULE_PARM_DESC(spi_dm_read_retries, "Re-issue a failed bulk data (page) read up to N times");

/* Experimental full-block read for a non-block tail. Disabled by default:
 * page bounds and byte-exact results have not been validated on this host.
 * A logged CMD53 count may represent bytes or blocks, so it does not establish
 * which transfer mode caused a failure.
 */
#define MORSE_SPI_BLOCK_TAIL_MIN 64
static bool spi_block_mode_tail;
module_param(spi_block_mode_tail, bool, 0644);
MODULE_PARM_DESC(spi_block_mode_tail, "Experimental full-block tail read (default N; unvalidated)");
module_param(spi_reg_read_retries, uint, 0644);
MODULE_PARM_DESC(spi_reg_read_retries, "Re-issue a failed 32-bit register read up to N times");
static uint spi_reg_read_recovered;
module_param(spi_reg_read_recovered, uint, 0444);
MODULE_PARM_DESC(spi_reg_read_recovered, "Register reads that succeeded on a retry (counter)");
static uint spi_reg_read_lost;
module_param(spi_reg_read_lost, uint, 0444);
MODULE_PARM_DESC(spi_reg_read_lost, "Register reads that failed after all retries (counter)");

/* SPI bus edge IRQ compatibility mode */
static bool spi_use_edge_irq;
module_param(spi_use_edge_irq, bool, 0644);
MODULE_PARM_DESC(spi_use_edge_irq, "Enable compatibility for edge IRQs on SPI");

static const struct spi_device_id morse_device_ids[] = {
	{ MORSE_SPI_DEVICE("mm610x-spi", mm61xx_chip_series) },
	{ MORSE_SPI_DEVICE("mm810x-spi", mm81xx_chip_series) },
	{ }
};

MODULE_DEVICE_TABLE(spi, morse_device_ids);

static const struct of_device_id morse_spi_of_match[] = {
	{.compatible = "morse,mm610x-spi", (const void *)&mm61xx_chip_series },
	{.compatible = "morse,mm810x-spi", (const void *)&mm81xx_chip_series },
	{ }
};

MODULE_DEVICE_TABLE(of, morse_spi_of_match);

static int morse_spi_probe(struct spi_device *spi);

static int morse_spi_setup(struct spi_device *spi, u32 max_speed_hz)
{
	int ret;

	spi->mode = SPI_MODE_0;
	spi->bits_per_word = 8;

	if (max_speed_hz) {
		pr_info("Overriding the device tree MaxClockSpeed=%d(MHz) with the provided MaxClockSpeed=%d(MHz)\n",
			spi->max_speed_hz / 1000000, max_speed_hz / 1000000);
		spi->max_speed_hz = max_speed_hz;
	}

	if (spi->max_speed_hz > MAX_SUPPORTED_SPI_CLK_SPEED) {
		dev_warn(&spi->dev, "SPI clock %d MHz is not supported by this chip, clipping to %d MHz\n",
			 spi->max_speed_hz / 1000000, MAX_SUPPORTED_SPI_CLK_SPEED / 1000000);
		spi->max_speed_hz = MAX_SUPPORTED_SPI_CLK_SPEED;
	}

	ret = spi_setup(spi);
	if (ret < 0) {
		dev_dbg(&spi->dev, "needs SPI mode %02x, %d kHz; %d\n",
			spi->mode, spi->max_speed_hz / 1000, ret);
		return ret;
	}

	return ret;
}

/* Hack to shift bits for problematic SPI controllers */
static void morse_shift_buffer(u8 *data, unsigned int len, u8 right_shift_bits)
{
	int ii;
	u8 next_overflow_bits;
	u8 overflow_bits;
	static const u8 max_shift = 7;

	right_shift_bits = min(right_shift_bits, max_shift);
	overflow_bits = (0xFF << (8 - right_shift_bits));

	for (ii = 0; ii < len; ii++) {
		next_overflow_bits = data[ii] << (8 - right_shift_bits);
		data[ii] = (data[ii] >> right_shift_bits) | overflow_bits;
		overflow_bits = next_overflow_bits;
	}
}

/* Shift a buffer left by n bits (1-7), filling the vacated bits at the end with 1s */
static void morse_lshift_buffer(u8 *data, unsigned int len, u8 n)
{
	unsigned int ii;

	if (!n || n > 7 || !len)
		return;
	for (ii = 0; ii + 1 < len; ii++)
		data[ii] = (data[ii] << n) | (data[ii + 1] >> (8 - n));
	data[len - 1] = (data[len - 1] << n) | (0xFF >> (8 - n));
}

/* Idle gap before every SPI transaction, so the chip can finish the previous one. */
static uint spi_pre_xfer_delay_us;
module_param(spi_pre_xfer_delay_us, uint, 0644);
MODULE_PARM_DESC(spi_pre_xfer_delay_us, "Sleep this many microseconds before each SPI transaction");

static int morse_spi_xfer(struct morse_spi *mspi, unsigned int len)
{
	int ret = 0;

	if (!len)
		return ret;

	if (spi_pre_xfer_delay_us)
		usleep_range(spi_pre_xfer_delay_us, spi_pre_xfer_delay_us + 20);

	if (len > SPI_MAX_TRANSACTION_SIZE) {
		WARN_ON(1);
		return -EIO;
	}

	mspi->t.len = len;
	ret = spi_sync_locked(mspi->spi, &mspi->m);
	if (spi_rx_shift_active)
		morse_lshift_buffer(mspi->data, len, spi_rx_shift_active);

	if (is_rk3288)
		morse_shift_buffer(mspi->data, len, 1);

	return ret;
}

/**
 * morse_spi_initsequence() - Initialisation sequence to bring up the chip in SPI mode.
 * @mspi: Morse SPI structure
 *
 * Do a burst with chipselect active-high.  We need to do this to meet the requirement of 74 clock
 * cycles with both chipselect and CMD (MOSI) high before CMD0 ... after the card has been powered
 * up to Vdd(min), and so is ready to take commands.
 *
 * Some cards are particularly needy of this (e.g. Viking "SD256") while most others don't seem to
 * care.
 *
 * Note that this is one of the places MMC/SD plays games with the SPI protocol.  Another is that
 * when chipselect is released while the card returns BUSY status, the clock must issue several
 * cycles with chipselect high before the card will stop driving its output.
 */
static void morse_spi_initsequence(struct morse_spi *mspi)
{
	struct spi_device *spi = mspi->spi;

#if KERNEL_VERSION(6, 4, 0) <= LINUX_VERSION_CODE
	if (spi_get_csgpiod(spi, 0)) {
		/* GPIO CS: the core ignores SPI_CS_HIGH, so clock with CS de-asserted instead */
		struct spi_transfer t = { .len = 18, .cs_off = 1 };
		struct spi_message m;

		memset(mspi->data, 0xFF, MM610X_BUF_SIZE);
		t.tx_buf = mspi->data;
		t.rx_buf = mspi->data;
		spi_message_init(&m);
		spi_message_add_tail(&t, &m);
		if (spi_sync_locked(spi, &m))
			dev_warn(&spi->dev, "CS-off training transfer failed\n");
		return;
	}
#endif

	spi->mode |= SPI_CS_HIGH;
	if (spi_setup(spi) != 0) {
		/* Just warn; most cards work without it. */
		dev_warn(&spi->dev, "can't change chip-select polarity\n");
		spi->mode &= ~SPI_CS_HIGH;
	} else {
		/* We will send only 0xFF for training */
		memset(mspi->data, 0xFF, MM610X_BUF_SIZE);
		morse_spi_xfer(mspi, 18);

		spi->mode &= ~SPI_CS_HIGH;
		if (spi_setup(spi) != 0) {
			/* Wot, we can't get the same setup we had before? */
			dev_err(&spi->dev, "can't restore chip-select polarity\n");
		}
	}
}

static void morse_spi_xfer_init(struct morse_spi *mspi)
{
	/* setup message from a single data buffer */
	spi_message_init(&mspi->m);

#if KERNEL_VERSION(6, 10, 0) > LINUX_VERSION_CODE
	mspi->m.is_dma_mapped = false;
#endif
	mspi->t.tx_buf = mspi->data;
	mspi->t.rx_buf = mspi->data;
	mspi->t.cs_change = 0;

	spi_message_add_tail(&mspi->t, &mspi->m);
}

/* Search for R1 response */
static int morse_spi_find_response(struct morse_spi *mspi, u8 *data, u8 *end, u8 **resp)
{
	u8 *cp = data;
	struct spi_device *spi = mspi->spi;
	struct morse *mors = spi_get_drvdata(spi);

	while (cp < end && (*cp == 0xff))
		cp++;

	/* Data block reads (R1 response types) may need more data... */
	if (cp == end) {
		MORSE_SPI_DBG(mors, "%s: SPI response missing\n", __func__);
		if (resp)
			*resp = NULL;
		return -ENODATA;
	}

	/* Use this to determine if the MISO line has shifted by one bit. */
	if (*cp == 0xFE) {
		MORSE_SPI_DBG(mors, "%s: SPI response bit shifted\n", __func__);
		if (resp)
			*resp = NULL;
		return -ECOMM;
	}

	if (*cp != 0x00) {
		if (spi_fail_dumps) {
			spi_fail_dumps--;
			print_hex_dump(KERN_INFO, "morse-badr1: ", DUMP_PREFIX_OFFSET, 32, 1,
				       data, min_t(size_t, end - data, 64), false);
		}
		MORSE_SPI_DBG(mors, "%s: SPI response error\n", __func__);
		if (resp)
			*resp = NULL;
		return -EPROTO;
	}

	/* point to next byte */
	cp++;

	/* Absorb an extra 0x00 if exist */
	if (cp < end && *cp == 0x00)
		cp++;

	if (resp)
		*resp = cp;

	return 0;
}

static int morse_spi_cmd(struct morse_spi *mspi, u8 cmd, u32 arg)
{
	int ret;
	u8 *cp = mspi->data;
	unsigned int buffer_size = SPI_COMMAND_BUF_SIZE;

	/*
	 * We can handle most commands (except block reads) in one full
	 * duplex I/O operation before either starting the next transfer
	 * (data block or command) or else deselecting the card.
	 *
	 * First, write 7 bytes:
	 *  - an all-ones byte to ensure the card is ready
	 *  - opcode byte (plus start and transmission bits)
	 *  - four bytes of big-endian argument
	 *  - crc7 (plus end bit) ... always computed, it's cheap
	 *
	 * We init the whole buffer to all-ones, which is what we need
	 * to write while we're reading (later) response data.
	 */
	if (enable_ext_xtal_init) {
		struct morse *mors = spi_get_drvdata(mspi->spi);

		if (mors->cfg->xtal_init_bus_trans_delay_ms)
			buffer_size += XTAL_TRANSFER_DELAY_BYTES;
	}

	memset(cp, 0xff, buffer_size);
	cp[1] = 0x40 | cmd;

	put_unaligned_be32(arg, cp + 2);

	cp[6] = crc7_be(0, cp + 1, 5) | 0x01;

	ret = morse_spi_xfer(mspi, buffer_size);

	if (ret)
		return ret;

	if (spi_dump_init) {
		spi_dump_init--;
		print_hex_dump(KERN_INFO, "morse-cmd: ", DUMP_PREFIX_OFFSET, 32, 1,
			       mspi->data, buffer_size, false);
	}
	if (spi_rx_lshift_bits < 0) {
		/* Auto: the R1 reply starts with a 0 bit; count the 1 bits in front of it */
		u8 *rp = mspi->data + SPI_RESP_OFFSET;
		u8 *re = mspi->data + buffer_size;

		while (rp < re && *rp == 0xFF)
			rp++;
		if (rp < re) {
			u8 lead = 0;

			while (lead < 8 && (*rp & (0x80 >> lead)))
				lead++;
			spi_rx_lshift_bits = lead;
			spi_rx_shift_active = lead;
			dev_info(&mspi->spi->dev, "SPI reply offset measured: %u bit(s)\n", lead);
			morse_lshift_buffer(mspi->data, buffer_size, lead);
		}
	}

	/*
	 * Except for data block reads, the whole response will already
	 * be stored in the scratch buffer.  It's somewhere after the
	 * command and the first byte we read after it.  We ignore that
	 * first byte.  After STOP_TRANSMISSION command it may include
	 * two data bits, but otherwise it's all ones.
	 */
	return morse_spi_find_response(mspi, mspi->data + SPI_RESP_OFFSET,
				       mspi->data + buffer_size, NULL);
}

static int morse_spi_cmd52(struct morse_spi *mspi, u8 fn, u8 data, u32 address)
{
	u32 arg = 0;
	u8 cmd = 0;
	u8 raw = 0;

	/*
	 * SDIO_CMD52 format as per PartE1_SDIO_Specification
	 * Start bit - 0
	 * Direction bit- 1
	 * Command Index (6bit) -SD_IO_RW_DIRECT
	 * rw bit - 0: read, 1: write
	 * Function (3 bits) - func 1 only supported now
	 * raw bit- read after write
	 * Stuff bit
	 * address - up to 17 bits
	 * Stuff bit
	 * data - up to 8 bits
	 * CRC- 7bit
	 * stop bit - Always 1
	 */
	cmd |= 0x40;		/* Direction , 1 = towards device, 0 = towardsFEATURE_ID_SPI host */
	cmd |= (SD_IO_RW_DIRECT & 0x3f);

	arg |= 0x1 << 31;
	arg |= (fn & 0x7) << 28;
	arg |= (raw & 0x1) << 27;
	arg |= (address & 0x1ffff) << 9;	/* 17bit address */

	/* We always do CMD52 writes */
	arg |= (data & 0xff);

	return morse_spi_cmd(mspi, cmd, arg);
}

/* Search for block start token response */
static u8 *morse_spi_find_token(struct morse_spi *mspi, u8 *data, u8 *end)
{
	u8 *cp = data;

	while (cp < end && *cp == 0xff)
		cp++;

	if (cp == end)
		goto exit;

	if ((*cp != SPI_TOKEN_SINGLE) && (*cp != SPI_TOKEN_MULTI_WRITE))
		goto exit;

	/* point to the next byte */
	cp++;

	return cp;

exit:
	MORSE_PR_ERR(FEATURE_ID_SPI, "%s failed\n", __func__);
	if (spi_fail_dumps) {
		spi_fail_dumps--;
		print_hex_dump(KERN_INFO, "morse-notoken: ", DUMP_PREFIX_OFFSET, 32, 1,
			       data, min_t(size_t, end - data, 128), false);
	}
	return NULL;
}

/* Search for data block response */
static u8 *morse_spi_find_data_ack(struct morse_spi *mspi, u8 *data, u8 *end)
{
	u8 *cp = data;

	while (cp < end && *cp == 0xff)
		cp++;

	if (cp == end)
		goto exit;

	if (SPI_MMC_RESPONSE_CODE(*cp) != SPI_RESPONSE_ACCEPTED)
		goto exit;

	/* point to the next byte */
	cp++;
	return cp;

exit:
	MORSE_PR_ERR(FEATURE_ID_SPI, "%s failed\n", __func__);
	return NULL;
}

static int morse_spi_crc_verify(u8 *data, u32 data_size)
{
	/* crc be16 */
	u8 *crcp = data + data_size;
	u16 crc = ((u16)(*crcp) << 8) + (u16)(*(crcp + 1));
	/* Calculate the CRC 8 bytes at a time to minimize the overhead and increase throughput */
	u16 crc_val = crc16xmodem_word(0, data, data_size);

	if (crc == crc_val)
		return 0;

	MORSE_PR_ERR(FEATURE_ID_SPI,
		     "%s failed expect 0x%04x found 0x%0x4\n", __func__, crc_val, crc);
	return -ECOMM;
}

static int morse_spi_put_cmd53(u8 fn, u32 address, u8 *data, u16 count, u8 write, bool block)
{
	u32 arg = 0;
	u8 cmd = 0;
	u8 opcode = 1;

	/* SDIO_CMD53 format as per PartE1_SDIO_Specification
	 * Start bit - 0
	 * Direction bit- 1
	 * Command Index(6bit) - SD_IO_RW_EXTENDED
	 * rw bit - 0: read, 1: write
	 * Function(3 bits) - func 1 only supported now
	 * Block mode bit - 0 is byte mode, 1 is block mode
	 * OP Code bit - 0 is fixed addr, 1 is incr addr
	 * address - up to 17 bits
	 * Byte/Blockcount - up to 9 bits
	 * CRC- 7bit
	 * stop bit - Always 1
	 */
	cmd |= 0x40;		/* Direction , 1 = towards device, 0 = towards host */
	cmd |= (SD_IO_RW_EXTENDED & 0x3f);

	arg |= (write & 0x1) << 31;
	arg |= (fn & 0x7) << 28;
	arg |= (opcode & 0x1) << 26;
	arg |= (address & 0x1ffff) << 9;	/* 17bit address */
	arg |= (count & 0x1ff);
	arg |= (block & 0x1) << 27;

	data[1] = 0x40 | cmd;
	put_unaligned_be32(arg, data + 2);
	data[6] = crc7_be(0, data + 1, 5) | 0x01;

	return SPI_COMMAND_SIZE;
}

/* if block flags is set, count is the number of blocks to send, else it's the number of bytes */
static int morse_spi_cmd53_read(struct morse_spi *mspi, u8 fn, u32 address, u8 *data, u16 count,
				bool block)
{
	u8 *cp = mspi->data;
	u8 *resp;
	u8 *end;
	u32 data_size;
	int i;

	memset(mspi->data, 0xFF, MM610X_BUF_SIZE);

	/* Insert command and argument */
	cp += morse_spi_put_cmd53(fn, address, cp, count, 0, block);

	resp = cp;

	/*
	 * Calculate number of clock cycles needed to get data.
	 * Transactions are either one block of few bytes (i.e less than
	 * MMC_SPI_BLOCKSIZE) or multiple block of MMC_SPI_BLOCKSIZE.
	 */

	/* Allow 4 bytes to get R1 response (usually comes in 2) */
	cp += 4;

	if (!block) {
		/* Scale bytes delay to block */
		u32 extra_bytes = (count * mspi->inter_block_delay_bytes) / MMC_SPI_BLOCKSIZE;

		/* Allow 4 bytes for CRC and another 10 bytes for start block token & chip delays
		 * (usually comes in 2).
		 */
		data_size = count + 4 + 4 + extra_bytes;
		if (!is_rk3288)
			data_size += spi_short_read_extra_bytes;
		if (is_rk3288)
			/* Short transactions are sometimes delayed. These extra bytes give enough
			 * cycles to receive all the data. This could be optimised to a lower
			 * number.
			 */
			data_size += 100;
	} else {
		/* Each block need 512 bytes + Token + chip delays */
		if (!is_rk3288)
			data_size = count * (MMC_SPI_BLOCKSIZE + mspi->inter_block_delay_bytes + 2);
		else
			data_size = count *
			    (MMC_SPI_BLOCKSIZE + (2 * mspi->inter_block_delay_bytes) + 2);
	}

	if (data_size > (MM610X_BUF_SIZE - (cp - mspi->data))) {
		struct spi_device *spi = mspi->spi;
		struct morse *mors = spi_get_drvdata(spi);

		MORSE_SPI_INFO(mors, "%s: data buffer too big, truncating: %u",
			       __func__, data_size);
	}
	data_size = min(data_size, (u32)(MM610X_BUF_SIZE - (cp - mspi->data)));
	cp += data_size;
	end = cp;

	morse_spi_xfer(mspi, end - mspi->data);
	if (spi_dump_init && !block) {
		spi_dump_init--;
		print_hex_dump(KERN_INFO, "morse-cmd53: ", DUMP_PREFIX_OFFSET, 32, 1,
			       mspi->data, min_t(u32, end - mspi->data, 96), false);
	}

	/*
	 * Response will already be stored in the data buffer.  It's
	 * somewhere after the command and the first byte we read after
	 * it. We ignore that first byte.
	 */

	/* Time to verify */
	if (morse_spi_find_response(mspi, resp, end, &cp))
		goto exit;

	data_size = block ? MMC_SPI_BLOCKSIZE : count;
	for (i = 0; i < (block ? count : 1); i++, data += data_size) {
		cp = morse_spi_find_token(mspi, cp, end);
		if (!cp)
			goto exit;

		if (morse_spi_crc_verify(cp, data_size)) {
			if (spi_fail_dumps) {
				spi_fail_dumps--;
				print_hex_dump(KERN_INFO, "morse-badcrc: ", DUMP_PREFIX_OFFSET, 32, 1,
					       mspi->data, min_t(size_t, end - mspi->data, 128), false);
			}
			goto exit;
		}

		memcpy(data, cp, data_size);
		cp += data_size + 4;
	}

	return count;

exit:
	MORSE_PR_ERR(FEATURE_ID_SPI, "%s failed\n", __func__);
	return -EPROTO;
}

#if KERNEL_VERSION(6, 0, 0) <= LINUX_VERSION_CODE
/*
 * Upstream Morse Micro spi.c polls MISO until the chip has released it after
 * a CMD53 write (morse_spi_wait_chip_ready). This fork predates that fix, so
 * the next command is issued while the chip still drives MISO low.
 *
 * Upstream's comment quotes a ~256us ceiling at 50MHz (8 bytes = 1.28us per
 * poll, 200 polls). At this board's 16MHz the same 8-byte poll costs ~4us, so
 * 200 polls is a ~800us ceiling. Each poll also goes through
 * morse_spi_xfer(), which applies spi_pre_xfer_delay_us per iteration, so
 * that delay multiplies the ceiling when it is non-zero.
 */
static uint spi_chip_busy_poll_bytes = 8;
module_param(spi_chip_busy_poll_bytes, uint, 0644);
MODULE_PARM_DESC(spi_chip_busy_poll_bytes,
		 "Bytes clocked per chip-BUSY poll (0 disables the poll)");

static uint spi_chip_busy_max_polls = 200;
module_param(spi_chip_busy_max_polls, uint, 0644);
MODULE_PARM_DESC(spi_chip_busy_max_polls,
		 "Maximum chip-BUSY polls per CMD53 write before giving up");

static uint spi_chip_busy_polls;
module_param(spi_chip_busy_polls, uint, 0444);
MODULE_PARM_DESC(spi_chip_busy_polls, "Chip-BUSY poll iterations performed (counter)");

static uint spi_chip_busy_waits;
module_param(spi_chip_busy_waits, uint, 0444);
MODULE_PARM_DESC(spi_chip_busy_waits, "CMD53 writes that had to wait for the chip (counter)");

static uint spi_chip_busy_timeouts;
module_param(spi_chip_busy_timeouts, uint, 0444);
MODULE_PARM_DESC(spi_chip_busy_timeouts, "CMD53 writes whose chip wait hit the poll ceiling (counter)");

/* Bounds on the runtime-tunable poll parameters. mspi->data is MM610X_BUF_SIZE
 * bytes, so poll_bytes must never exceed it, and max_polls holds the shared
 * SPI bus mutex, so an unbounded value would stall all traffic.
 */
#define SPI_CHIP_BUSY_POLL_BYTES_MAX	64
#define SPI_CHIP_BUSY_MAX_POLLS_MAX	2000

/**
 * morse_spi_wait_chip_ready() - Poll MISO until the chip is ready after a CMD53 write.
 * @mspi: Morse SPI structure containing the shared data buffer and SPI transfer state.
 *
 * After a CMD53 write the chip holds MISO=0 while committing received data
 * internally. The SDIO SPI protocol requires MISO to return to 0xFF before the
 * next command is issued. Clocks spi_chip_busy_poll_bytes-byte bursts of 0xFF
 * and scans the received bytes for 0xFF (MISO released). Repeats up to
 * spi_chip_busy_max_polls times before giving up.
 *
 * Both parameters are clamped here because they are writable at runtime.
 *
 * @ret: 0 if MISO returned to 0xFF (chip ready), else error code
 */
static int morse_spi_wait_chip_ready(struct morse_spi *mspi)
{
	unsigned int poll_bytes = min(spi_chip_busy_poll_bytes,
				      SPI_CHIP_BUSY_POLL_BYTES_MAX);
	unsigned int max_polls = min(spi_chip_busy_max_polls,
				    SPI_CHIP_BUSY_MAX_POLLS_MAX);
	unsigned int i;

	for (i = 0; i < max_polls; i++) {
		unsigned int j;

		memset(mspi->data, 0xFF, poll_bytes);
		if (morse_spi_xfer(mspi, poll_bytes))
			return -EIO;

		spi_chip_busy_polls++;
		for (j = 0; j < poll_bytes; j++) {
			if (mspi->data[j] == 0xFF)
				return 0;
		}
	}
	return -ETIMEDOUT;
}
#endif

static int morse_spi_cmd53_write(struct morse_spi *mspi, u8 fn, u32 address, u8 *data, u16 count,
				 u8 block)
{
	u8 *cp = mspi->data;
	u8 *resp;
	u8 *end;
	u8 *ack = cp;
	u32 data_size;
	int i;

	memset(mspi->data, 0xFF, MM610X_BUF_SIZE);
	/* Insert command and argument */
	cp += morse_spi_put_cmd53(fn, address, cp, count, 1, block);

	/* Mark response point */
	resp = cp;

	/* Calculate number of clock cycles needed to get data.
	 * Transactions are either one block of few bytes (i.e less than
	 * MMC_SPI_BLOCKSIZE) or multiple blocks of MMC_SPI_BLOCKSIZE.
	 */
	/* Allow 4 bytes to get R1 response (usually comes in 2) */
	cp += 4;

	/* Allow 4 bytes to get 0xFF (i.e MISO ready) */
	cp += 4;

	data_size = block ? MMC_SPI_BLOCKSIZE : count;
	for (i = 0; i < (block ? count : 1); i++, data += MMC_SPI_BLOCKSIZE) {
		/*
		 * Calculate the CRC 8 bytes at a time to minimize overhead and increase throughput
		 */
		u16 crc = crc16xmodem_word(0, data, data_size);

		/* WR: ACK should be set below (after sending the block). However for
		 * seems the chip is providing the ACKs (some times) a bit too early.
		 * For this we start searching for an ACK once we start sending data.
		 */
		/* Mark data ack point */
		if (i == 0)
			ack = cp;

		/* tx token */
		*cp = block ? SPI_TOKEN_MULTI_WRITE : SPI_TOKEN_SINGLE;
		cp++;

		/* data */
		if (cp + data_size > mspi->data + MM610X_BUF_SIZE) {
			struct spi_device *spi = mspi->spi;
			struct morse *mors = spi_get_drvdata(spi);

			MORSE_SPI_INFO(mors, "%s: data buffer too big (%u)",
				       __func__, (u32)((cp + data_size) - mspi->data));

			return -ENOMEM;
		}
		memcpy(cp, data, data_size);
		cp += data_size;

		/* crc */
		*cp = (crc & 0xFF00) >> 8;
		*(cp + 1) = (crc & 0xFF);
		cp += sizeof(crc);

		/* Allow more bytes for status and chip processing (depends on CLK) */
		if (block)
			cp += mspi->inter_block_delay_bytes;
		else
			cp += spi_post_write_status_bytes;
	}

	if (enable_ext_xtal_init) {
		struct morse *mors = spi_get_drvdata(mspi->spi);

		if (mors->cfg->xtal_init_bus_trans_delay_ms)
			cp += XTAL_TRANSFER_DELAY_BYTES;
	}

	/* Do the actual transfer */
	end = cp;

	morse_spi_xfer(mspi, end - mspi->data);

	/* Time to verify */
	if (morse_spi_find_response(mspi, resp, end, &cp))
		goto exit;

	/* If in block mode, start searching for the data ack exactly where it is expected.
	 * This will improve the throughput. For 14 * 512 Bytes of data transfer, the time
	 * it takes to find the response is reduced from 33 uS to 1 uS
	 */
	ack += block ? (1 /* TOKEN */  + MMC_SPI_BLOCKSIZE /* data size */  + 2 /* crc */) : 0;
	data_size =
	    1 /* TOKEN */  + MMC_SPI_BLOCKSIZE + 2 /* crc */  + mspi->inter_block_delay_bytes;
	for (i = 0; i < (block ? count : 1); i++, ack += data_size) {
		cp = ack;
		cp = morse_spi_find_data_ack(mspi, cp, end);
		if (!cp)
			goto exit;
	}

#if KERNEL_VERSION(6, 0, 0) <= LINUX_VERSION_CODE
	/*
	 * After the last block's data-response token, the chip holds MISO=0 while
	 * committing data internally. The next command must not be issued until
	 * MISO returns to 0xFF. Upstream Morse Micro spi.c waits for this; this
	 * fork did not, so the next CMD53 can be issued while the chip is still
	 * committing the previous one. Whether that is what causes this board's
	 * CMD53 read failures at fn=1 0x6050 is untested, and its effect on the
	 * interrupt storm is untested too.
	 */
	while (cp < end && *cp != 0xFF)
		cp++;

	if (cp == end && spi_chip_busy_poll_bytes) {
		/* Chip still busy past the captured window; poll until MISO returns to 0xFF. */
		spi_chip_busy_waits++;
		if (morse_spi_wait_chip_ready(mspi)) {
			spi_chip_busy_timeouts++;
			/* Report at most once every 64 timeouts: this can fire per
			 * transaction and would otherwise flood the log.
			 */
			if ((spi_chip_busy_timeouts & 0x3f) == 1)
				dev_err(&mspi->spi->dev,
					"%s: Chip busy timeout after CMD53 write\n",
					__func__);
			/* Deliberately do NOT fail the write. morse_spi_find_data_ack()
			 * already succeeded, so the chip acknowledged the data and
			 * only its internal commit is outstanding; the poll has
			 * already given it the ceiling. Upstream returns an error
			 * here, which would discard an acknowledged write and
			 * could fail CMD63 init - and on this board the radio is
			 * the only management path. This is the one deliberate
			 * deviation from upstream in this backport; the counters
			 * record it so it can be revisited.
			 */
		}
	}
#endif

	return count;

exit:
	MORSE_PR_ERR(FEATURE_ID_SPI, "%s failed\n", __func__);
	return -EPROTO;
}

static void spi_log_err(struct morse_spi *mspi, const char *operation, unsigned int fn,
			unsigned int address, unsigned int len, int ret)
{
	struct morse *mors = spi_get_drvdata(mspi->spi);

	if (!mors)
		return;

	MORSE_SPI_ERR(mors, "spi: %s fn=%d 0x%08x:%d r=0x%08x b=0x%08x (ret:%d)",
		      operation, fn, address, len, mspi->register_addr_base,
		      mspi->bulk_addr_base, ret);
}

static u32 morse_spi_calculate_base_address(u32 address, u8 access)
{
	return (address & MORSE_SDIO_RW_ADDR_BOUNDARY_MASK) | (access & 0x3);
}

static int morse_spi_set_func_address_base(struct morse_spi *mspi, u32 address, u8 access,
					   bool bulk)
{
	int ret = 0;
	u8 base[4];
	const char *operation = "set_address_base";
	u32 calculated_addr_base = morse_spi_calculate_base_address(address, access);
	u32 *current_addr_base = bulk ? &mspi->bulk_addr_base : &mspi->register_addr_base;
	bool base_addr_is_unset = (*current_addr_base == MORSE_SPI_BASE_ADDR_UNSET);
	u8 func_to_use = bulk ? SPI_SDIO_FUNC_2 : SPI_SDIO_FUNC_1;
	struct spi_device *spi = mspi->spi;
	struct morse *mors = spi_get_drvdata(spi);

	if ((*current_addr_base) == calculated_addr_base && !base_addr_is_unset)
		return ret;

	base[0] = (u8)((address & 0x00FF0000) >> 16);
	base[1] = (u8)((address & 0xFF000000) >> 24);
	base[2] = access & 0x3;	/* 1, 2 or 4 byte access */

	MORSE_SPI_DBG(mors, "%s: fn[%d] addr:0x%08x access:%s", __func__, func_to_use, address,
		      (access == MORSE_CONFIG_ACCESS_1BYTE) ? "1b" : "4b");

	/* Write them as single bytes for now */
	if (base_addr_is_unset ||
	    (base[0] != (u8)(((*current_addr_base) & 0x00FF0000) >> 16))) {
		ret = morse_spi_cmd52(mspi, func_to_use, base[0], MORSE_REG_ADDRESS_WINDOW_0);
		if (ret) {
			spi_log_err(mspi, operation, func_to_use, MORSE_REG_ADDRESS_WINDOW_0, 1,
				    ret);
			goto err;
		}
	}

	if (base_addr_is_unset ||
	    (base[1] != (u8)(((*current_addr_base) & 0xFF000000) >> 24))) {
		ret = morse_spi_cmd52(mspi, func_to_use, base[1], MORSE_REG_ADDRESS_WINDOW_1);
		if (ret) {
			spi_log_err(mspi, operation, func_to_use, MORSE_REG_ADDRESS_WINDOW_1, 1,
				    ret);
			goto err;
		}
	}

	if (base_addr_is_unset ||
	    (base[2] != (u8)(((*current_addr_base) & 0x3)))) {
		ret = morse_spi_cmd52(mspi, func_to_use, base[2], MORSE_REG_ADDRESS_CONFIG);
		if (ret) {
			spi_log_err(mspi, operation, func_to_use, MORSE_REG_ADDRESS_CONFIG, 1,
				    ret);
			goto err;
		}
	}

	*current_addr_base = calculated_addr_base;
	return ret;

err:
	*current_addr_base = MORSE_SPI_BASE_ADDR_UNSET;
	return ret;
}

static int morse_spi_get_func(struct morse_spi *mspi, u32 address, ssize_t size, u8 access)
{
	int ret = 0;
	int func_to_use;
	u32 calculated_base_address = morse_spi_calculate_base_address(address, access);

	if (size > sizeof(u32)) {
		ret = morse_spi_set_func_address_base(mspi, address, access, true);
		MORSE_WARN_ON(FEATURE_ID_SPI, mspi->bulk_addr_base == 0);
		func_to_use = SPI_SDIO_FUNC_2;
	} else if (mspi->bulk_addr_base == calculated_base_address) {
		func_to_use = SPI_SDIO_FUNC_2;
	} else {
		ret = morse_spi_set_func_address_base(mspi, address, access, false);
		MORSE_WARN_ON(FEATURE_ID_SPI, mspi->register_addr_base == 0);
		func_to_use = SPI_SDIO_FUNC_1;
	}

	return (!ret) ? func_to_use : ret;
}

static void morse_spi_reset_base_address(struct morse_spi *mspi)
{
	mspi->bulk_addr_base = MORSE_SPI_BASE_ADDR_UNSET;
	mspi->register_addr_base = MORSE_SPI_BASE_ADDR_UNSET;
}

static int morse_spi_mem_read(struct morse_spi *mspi, u32 address, u8 *data, u32 size)
{
	int ret = 0;
	struct spi_device *spi = mspi->spi;
	struct morse *mors = spi_get_drvdata(spi);
	u32 bytes = size & (MMC_SPI_BLOCKSIZE - 1);
	u32 blks = (size - bytes) / MMC_SPI_BLOCKSIZE;
	u32 blks_done = 0;
	int access = (size & 0x3) ? MORSE_CONFIG_ACCESS_1BYTE : MORSE_CONFIG_ACCESS_4BYTE;
	int func_to_use;

	mutex_lock(&mspi->lock);

	func_to_use = morse_spi_get_func(mspi, address, size, access);
	if (func_to_use != SPI_SDIO_FUNC_1 && func_to_use != SPI_SDIO_FUNC_2) {
		ret = -EOPNOTSUPP;
		goto exit;
	}

	address &= 0xFFFF;	/* remove base and keep offset */
	if (blks) {
		/* we only have 4K per SPI transaction */
		while (blks - blks_done) {
			int blk_count = min_t(int, mspi->max_block_count, blks - blks_done);
			u32 next_addr = address + blks_done * MMC_SPI_BLOCKSIZE;

			ret = morse_spi_cmd53_read(mspi, func_to_use,
						   next_addr,
						   data + blks_done * MMC_SPI_BLOCKSIZE,
						   blk_count, 1);
			if (ret < 0) {
				spi_log_err(mspi, "cmd53_read", func_to_use, next_addr, blk_count,
					    ret);
				goto exit;
			}

			blks_done += blk_count;
		}
	}

	if (bytes) {
		u32 next_addr = address + blks_done * MMC_SPI_BLOCKSIZE;
		u8 *dst = data + blks_done * MMC_SPI_BLOCKSIZE;

		/* Address here is the 16-bit window offset; a full block must not cross it. */
		if (spi_block_mode_tail && size >= MORSE_SPI_BLOCK_TAIL_MIN &&
		    next_addr + MMC_SPI_BLOCKSIZE <= 0x10000) {
			ret = morse_spi_cmd53_read(mspi, func_to_use, next_addr,
						   mspi->tail_buf, 1, 1);
			if (ret >= 0)
				memcpy(dst, mspi->tail_buf, bytes);
			else
				spi_log_err(mspi, "cmd53_read(tail-blk)", func_to_use,
					    next_addr, bytes, ret);
		}
		if (!spi_block_mode_tail || size < MORSE_SPI_BLOCK_TAIL_MIN ||
		    next_addr + MMC_SPI_BLOCKSIZE > 0x10000 || ret < 0) {
			/* Byte mode: the default path, and the fallback if the block read failed. */
			ret = morse_spi_cmd53_read(mspi, func_to_use, next_addr, dst, bytes, 0);
			if (ret < 0) {
				spi_log_err(mspi, "cmd53_read", func_to_use, next_addr, bytes, ret);
				goto exit;
			}
		}
	}

	/* Observed sometimes that SPI read repeats the first 4-bytes word twice,
	 * overwriting second word (hence, tail will be overwritten with 'sync' byte). When this
	 * happens, reading will fetch the correct word.
	 * NB: if repeated again, pass it anyway and upper layers will handle it
	 */
	if (access == MORSE_CONFIG_ACCESS_4BYTE && size >= 8) {
		if (mors->cfg->bus_double_read &&
		    (*(u32 *)data) && (!memcmp(data, data + 4, 4))) {
			/* morse_spi_cmd53_read repeats first word. Lets try one more time before
			 * passing up
			 */
			morse_spi_cmd53_read(mspi, func_to_use, address, data, 8, 0);
		}
	}

	mutex_unlock(&mspi->lock);
	return size;

exit:
	mutex_unlock(&mspi->lock);
	return ret;
}

static int morse_spi_mem_write(struct morse_spi *mspi, u32 address, u8 *data, u32 size)
{
	int ret = 0;
	u32 bytes = size & (MMC_SPI_BLOCKSIZE - 1);
	u32 blks = (size - bytes) / MMC_SPI_BLOCKSIZE;
	u32 blks_done = 0;
	int access = (size & 0x3) ? MORSE_CONFIG_ACCESS_1BYTE : MORSE_CONFIG_ACCESS_4BYTE;
	int func_to_use;

	mutex_lock(&mspi->lock);

	func_to_use = morse_spi_get_func(mspi, address, size, access);
	if (func_to_use != SPI_SDIO_FUNC_1 && func_to_use != SPI_SDIO_FUNC_2) {
		ret = -EOPNOTSUPP;
		goto exit;
	}

	address &= 0xFFFF;	/* remove base and keep offset */
	if (blks) {
		/* we only have 4K per SPI transaction */
		while (blks - blks_done) {
			int blk_count = min_t(int, mspi->max_block_count, blks - blks_done);
			u32 next_addr = address + blks_done * MMC_SPI_BLOCKSIZE;

			ret = morse_spi_cmd53_write(mspi, func_to_use,
						    next_addr,
						    data + blks_done * MMC_SPI_BLOCKSIZE,
						    blk_count, 1);
			if (ret < 0) {
				spi_log_err(mspi, "cmd53_write", func_to_use, next_addr, blk_count,
					    ret);
				goto exit;
			}

			blks_done += blk_count;
		}
	}

	if (bytes) {
		u32 next_addr = address + blks_done * MMC_SPI_BLOCKSIZE;

		ret = morse_spi_cmd53_write(mspi, func_to_use, next_addr,
					    data + blks_done * MMC_SPI_BLOCKSIZE, bytes, 0);
		if (ret < 0) {
			spi_log_err(mspi, "cmd53_write", func_to_use, next_addr, bytes, ret);
			goto exit;
		}
	}

	mutex_unlock(&mspi->lock);
	return size;

exit:
	mutex_unlock(&mspi->lock);
	return ret;
}

static int morse_spi_write_until_done(struct morse_spi *spi, u32 address,
				      ssize_t len, const u8 *data)
{
	int bytes_written = -1;
	u32 offset = 0;

	while (offset < len) {
		bytes_written = morse_spi_mem_write(spi,
						    address + offset,
						    (u8 *)(data + offset),
						    min((ssize_t)(len - offset),
							(ssize_t)SPI_MAX_TRANSFER_SIZE));
		if (bytes_written < 0)
			return bytes_written;

		offset += bytes_written;
	}
	return bytes_written;
}

static int morse_spi_dm_write(struct morse *mors, u32 address, const u8 *data, int len)
{
	int ret;
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;
	int remaining = len;
	int offset = 0;

	if (WARN_ON(len < 0))
		return -EINVAL;

	while (remaining > 0) {
		/*
		 * We can only write up to the end of a single window in
		 * each write operation.
		 */
		u32 window_end = (address + offset) | ~MORSE_SDIO_RW_ADDR_BOUNDARY_MASK;

		len = min(remaining, (int)(window_end + 1 - address - offset));
		ret = morse_spi_write_until_done(mspi, address + offset,
						 (ssize_t)len, (u8 *)(data + offset));
		if (ret != len)
			goto err;

		offset += len;
		MORSE_WARN_ON(FEATURE_ID_SPI, len > remaining);
		remaining -= len;
	}

	return 0;

err:
	MORSE_SPI_ERR(mors, "%s failed %d\n", __func__, ret);
	return -EIO;
}

static int morse_spi_read_until_done(struct morse_spi *spi, u32 address,
				     ssize_t len, const u8 *data)
{
	int bytes_read = -1;
	u32 offset = 0;

	while (offset < len) {
		bytes_read = morse_spi_mem_read(spi,
						address + offset,
						(u8 *)(data + offset),
						min((ssize_t)(len - offset),
						    (ssize_t)SPI_MAX_TRANSFER_SIZE));
		if (bytes_read < 0)
			return bytes_read;

		offset += bytes_read;
	}
	return bytes_read;
}

static int morse_spi_dm_read(struct morse *mors, u32 address, u8 *data, int len)
{
	int ret;
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;
	int remaining = len;
	int offset = 0;

	if (WARN_ON(len < 0))
		return -EINVAL;

	while (remaining > 0) {
		/*
		 * We can only read up to the end of a single window in
		 * each read operation.
		 */
		u32 window_end = (address + offset) | ~MORSE_SDIO_RW_ADDR_BOUNDARY_MASK;

		len = min(remaining, (int)(window_end + 1 - address - offset));
		{
			uint attempt;

			for (attempt = 0; ; attempt++) {
				ret = morse_spi_read_until_done(mspi, address + offset,
								(ssize_t)len, data + offset);
				if (ret == len) {
					if (attempt)
						spi_reg_read_recovered++;
					break;
				}
				if (attempt >= spi_dm_read_retries) {
					spi_reg_read_lost++;
					goto err;
				}
			}
		}

		offset += len;
		MORSE_WARN_ON(FEATURE_ID_SPI, len > remaining);
		remaining -= len;
	}

	return 0;

err:
	MORSE_SPI_ERR(mors, "%s failed %d\n", __func__, ret);
	return -EIO;
}

static int morse_spi_reg32_write(struct morse *mors, u32 address, u32 value)
{
	int ret = 0;
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;

	ret = morse_spi_mem_write(mspi, address, (u8 *)&value, sizeof(value));

	/* Reset base address after software reset */
	if (address == MORSE_REG_RESET(mors) && value == MORSE_REG_RESET_VALUE(mors)) {
		MORSE_SPI_DBG(mors, "SPI reset detected, invalidating base addr\n");
		morse_spi_reset_base_address(mspi);
	}

	if (ret == sizeof(value))
		return 0;

	MORSE_SPI_ERR(mors, "%s failed (errno=%d)\n", __func__, (int)ret);
	return -EIO;
}

static int morse_spi_reg32_read(struct morse *mors, u32 address, u32 *value)
{
	int ret = 0;
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;

	unsigned int attempt;

	for (attempt = 0; ; attempt++) {
		ret = morse_spi_mem_read(mspi, address, (u8 *)value, sizeof(*value));
		if (ret == sizeof(*value)) {
			if (attempt)
				spi_reg_read_recovered++;
			return 0;
		}
		if (attempt >= spi_reg_read_retries)
			break;
		/* Force the next attempt to re-send the window/base address */
		morse_spi_reset_base_address(mspi);
	}

	spi_reg_read_lost++;
	MORSE_SPI_ERR(mors, "%s failed (errno=%d) after %u attempts (recovered %u, lost %u)\n",
		      __func__, (int)ret, attempt + 1, spi_reg_read_recovered,
		      spi_reg_read_lost);
	return -EIO;
}

static void morse_spi_set_inter_block_delay(struct morse *mors, bool burst_enabled)
{
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;

	if (spi_inter_block_delay_bytes)
		mspi->inter_block_delay_bytes = spi_inter_block_delay_bytes;
	else
		mspi->inter_block_delay_bytes =
			mors->cfg->get_spi_inter_block_delay_ns(burst_enabled) /
			((SPI_CLK_PERIOD_NANO_S(mspi->spi->max_speed_hz) * 8));

	mspi->max_block_count =
		SPI_MAX_TRANSACTION_SIZE /
		(MMC_SPI_BLOCKSIZE + mspi->inter_block_delay_bytes);
}

static int morse_spi_request_mem_access(struct morse *mors, u32 address, int len)
{
	return mem_access_request(mors, morse_spi_set_inter_block_delay, address, len);
}

static irqreturn_t morse_spi_irq_handler(int irq, struct morse_spi *mspi)
{
	int ret = 0;
	struct morse *mors = spi_get_drvdata(mspi->spi);

	MORSE_WARN_ON(FEATURE_ID_SPI, !mors);
	/*
	 * If we are using edge interrupts, we need to continuously service the IRQ until
	 * either the chip has cleared all its IRQ bits, or the pin goes high again.
	 */
	do {
		morse_claim_bus(mors);
		ret = morse_hw_irq_handle(mors);
		morse_release_bus(mors);
	} while (spi_use_edge_irq && ret && !gpio_get_value(mors->cfg->gpios.spi_irq));

	return IRQ_HANDLED;
}

static void morse_spi_enable_irq(struct morse_spi *mspi)
{
	struct spi_device *spi = mspi->spi;
	struct morse *mors = spi_get_drvdata(spi);

	if (spi->irq == gpio_to_irq(mors->cfg->gpios.spi_irq))
		enable_irq(spi->irq);
}

static void morse_spi_disable_irq(struct morse_spi *mspi)
{
	struct spi_device *spi = mspi->spi;
	struct morse *mors = spi_get_drvdata(spi);

	if (spi->irq == gpio_to_irq(mors->cfg->gpios.spi_irq))
		disable_irq(spi->irq);
}

static int morse_spi_setup_irq(struct morse_spi *mspi)
{
	int ret;
	struct spi_device *spi = mspi->spi;
	struct morse *mors = spi_get_drvdata(spi);

	/* Register GPIO IRQ */
	ret = gpio_request(mors->cfg->gpios.spi_irq, "mm610x_spi_irq_gpio");
	if (ret < 0) {
		MORSE_PR_ERR(FEATURE_ID_SPI, "Failed to acquire spi irq gpio.\n");
		return ret;
	}

	/* Setup pull-down */
	gpio_direction_input(mors->cfg->gpios.spi_irq);
	spi->irq = gpio_to_irq(mors->cfg->gpios.spi_irq);

	/* Enable interrupts from Chip */
	ret = morse_spi_cmd52(mspi, SPI_SDIO_FUNC_0,
			      SDIO_CCCR_IEN_IENM | SDIO_CCCR_IEN_IEN1, SDIO_CCCR_IEN_ADDR);
	if (!ret)
		ret = morse_spi_cmd52(mspi, SPI_SDIO_FUNC_0,
				      SDIO_CCCR_BIC_ECSI, SDIO_CCCR_BIC_ADDR);

	if (!ret)
		/*
		 * SPI_INT polarity measured on the Alta (Heltec HT-HC01P HAT).
		 *
		 * With GPIOA_6 (pin 55) configured `input bias pull up` the line
		 * still reads lo at idle, and under traffic it pulses high
		 * (34 high samples in 56,616 over 3 s, always lo at idle), while
		 * INT1_STS reads 0. So the signal is active-HIGH on this board:
		 * idle low, high while an interrupt is pending.
		 *
		 * IRQF_TRIGGER_LOW therefore fires on the idle level forever -
		 * ~17,400 interrupts/s, ~57% of CPU0 - which is the "storm".
		 * Trigger HIGH instead; the edge equivalent is RISING (the
		 * earlier FALLING trial delivered zero interrupts because the
		 * edge is rising, not falling).
		 */
		ret = request_threaded_irq(spi->irq, NULL,
					   (irq_handler_t)morse_spi_irq_handler,
					   (spi_use_edge_irq ? IRQF_TRIGGER_RISING :
					    IRQF_TRIGGER_HIGH) | IRQF_ONESHOT, "Morse SPI IRQ",
					   mspi);

	return ret;
}

static void morse_spi_remove_irq(struct morse_spi *mspi)
{
	struct spi_device *spi = mspi->spi;
	struct morse *mors = spi_get_drvdata(spi);

	free_irq(spi->irq, mspi);
	spi->irq = 0;
	gpio_free(mors->cfg->gpios.spi_irq);
}

static void morse_spi_set_irq(struct morse *mors, bool enable)
{
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;

	if (enable)
		morse_spi_enable_irq(mspi);
	else
		morse_spi_disable_irq(mspi);
}

static void morse_spi_reset(int reset_pin, struct spi_device *spi)
{
	unsigned int delay_ms = 80;

	if (enable_ext_xtal_init)
		delay_ms = 100;

	morse_hw_reset(reset_pin);

	/* Introduce a short delay to make sure the chip/SPI controller is fully reset */
	mdelay(delay_ms);
}

#if KERNEL_VERSION(5, 18, 0) > LINUX_VERSION_CODE
static int morse_spi_remove(struct spi_device *spi)
#else
static void morse_spi_remove(struct spi_device *spi)
#endif
{
	struct morse *mors;
	int ret;
	int reset_gpio = -1;
	bool detach_hw;
	bool is_hw_detached = false;

	mors = spi_get_drvdata(spi);
	if (mors) {
		struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;

		reset_gpio = mors->cfg->gpios.reset;
		detach_hw = morse_hw_can_detach(mors);
		is_hw_detached = detach_hw;

		if (morse_test_mode_is_interactive(test_mode)) {
			morse_mac_health_check_finish(mors);
			morse_mac_unregister(mors);
			morse_spi_disable_irq(mspi);
			mors->cfg->ops->finish(mors);
			flush_workqueue(mors->chip_wq);
			destroy_workqueue(mors->chip_wq);
			flush_workqueue(mors->net_wq);
			destroy_workqueue(mors->net_wq);
			if (detach_hw) {
				/* Trigger detach interrupt but don't wait for it since
				 * we are removing the driver anyway
				 */
				ret = morse_hw_trigger_detach(mors);
				if (ret) {
					is_hw_detached = false;
					MORSE_ERR(mors,
						"%s: failed to detach from hardware (ret:%d)\n",
						__func__, ret);
				} else {
					MORSE_INFO(mors, "%s: Detached from hardware\n", __func__);
				}
			}
		} else {
			morse_spi_disable_irq(mspi);
		}

		morse_spi_remove_irq(mspi);
		kfree(mspi->data);
#ifdef CONFIG_MORSE_USER_ACCESS
		uaccess_device_unregister(mors);
		uaccess_cleanup(morse_spi_uaccess);
		morse_spi_uaccess = NULL;
#endif
		morse_sysfs_finish(mors);
		morse_mac_destroy(mors);
		dev_set_drvdata(&spi->dev, NULL);
	}

	dev_info(&spi->dev, "Morse SPI device removed\n");
	if (!is_hw_detached && reset_gpio >= 0)
		morse_spi_reset(reset_gpio, spi);
#if KERNEL_VERSION(5, 18, 0) > LINUX_VERSION_CODE
	return 0;
#endif
}

static void morse_spi_claim_bus(struct morse *mors)
{
	struct morse_spi *mspi;

	mspi = (struct morse_spi *)mors->drv_priv;
	mutex_lock(&mspi->bus_lock);
}

static void morse_spi_release_bus(struct morse *mors)
{
	struct morse_spi *mspi;

	mspi = (struct morse_spi *)mors->drv_priv;
	mutex_unlock(&mspi->bus_lock);
}

static int morse_spi_bus_reset(struct morse *mors)
{
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;
	struct spi_device *spi = mspi->spi;

	mors->recovery.ignore_detach = true;
	morse_spi_remove(spi);

	return morse_spi_probe(spi);
}

static void morse_spi_bus_enable(struct morse *mors, bool enable)
{
	struct morse_spi *mspi = (struct morse_spi *)mors->drv_priv;

	if (enable) {
		mspi->enabled = true;
		mors->bus_ops->set_irq(mors, 1);
		MORSE_SPI_DBG(mors, "%s: enabling bus\n", __func__);
	} else {
		mors->bus_ops->set_irq(mors, 0);
		morse_spi_reset_base_address(mspi);
		mspi->enabled = false;
		MORSE_SPI_DBG(mors, "%s: disabling bus\n", __func__);
	}
}

static void morse_spi_config_burst_mode(struct morse *mors, bool enable_burst)
{
	if (mors->cfg->enable_sdio_burst_mode)
		mors->cfg->enable_sdio_burst_mode(mors, enable_burst);

	morse_spi_set_inter_block_delay(mors, enable_burst);
}

static const struct morse_bus_ops morse_spi_ops = {
	.dm_read = morse_spi_dm_read,
	.dm_write = morse_spi_dm_write,
	.reg32_read = morse_spi_reg32_read,
	.reg32_write = morse_spi_reg32_write,
	.request_mem_access = morse_spi_request_mem_access,
	.set_bus_enable = morse_spi_bus_enable,
	.claim = morse_spi_claim_bus,
	.release = morse_spi_release_bus,
	.reset = morse_spi_bus_reset,
	.set_irq = morse_spi_set_irq,
	.config_burst_mode = morse_spi_config_burst_mode,
	.bulk_alignment = MORSE_DEFAULT_BULK_ALIGNMENT
};

static int morse_spi_probe(struct spi_device *spi)
{
	int i, ret = 0;
	int reset_gpio = -1;
	struct morse *mors = NULL;
	struct morse_spi *mspi;
	struct morse_gpios gpios;
	const struct of_device_id *match;
	struct morse_chip_series *mors_chip_series;
	bool health_check_init_done = false;
	bool ps_initiated = false;
	bool irq_enabled = false;
	bool if_initiated = false;
	bool mspi_data_allocated = false;
	bool uaccess_allocated = false;
	bool uaccess_registered = false;
	bool sysfs_init = false;
	const bool reset_hw = false;
	bool attach = false;
	bool attach_failed = false;

	match = of_match_device(of_match_ptr(morse_spi_of_match), &spi->dev);
	if (match)
		mors_chip_series = (struct morse_chip_series *)match->data;
	else
		mors_chip_series = (struct morse_chip_series *)spi_get_device_id(spi)->driver_data;

	/* if spi_clock_speed is provided, it will override the device tree value */
	ret = morse_spi_setup(spi, spi_clock_speed);
	if (ret < 0) {
		pr_err("morse_spi_setup failed\n");
		goto err_exit;
	}

	mors = morse_mac_create(sizeof(*mspi), &spi->dev);
	if (!mors) {
		dev_err(&spi->dev, "morse_mac_create failed\n");
		return -ENOMEM;
	}

	ret = morse_sysfs_init(mors);
	if (ret) {
		dev_err(&spi->dev, "morse_sysfs_init failed: %d\n", ret);
		goto err_exit;
	}
	sysfs_init = true;

	morse_hw_headless_init(mors);

	/* update chip configuration */
	mors->bus_ops = &morse_spi_ops;
	mors->bus_type = MORSE_HOST_BUS_TYPE_SPI;

	/* preallocate dma buffers */
	mspi = (struct morse_spi *)mors->drv_priv;
	mspi->data = kmalloc(MM610X_BUF_SIZE, GFP_KERNEL);
	if (!mspi->data) {
		MORSE_SPI_ERR(mors, "%s Failed to allocate DMA buffers (size=%d bytes)\n",
			      __func__, MM610X_BUF_SIZE);
		ret = -ENOMEM;
		goto err_exit;
	}
	mspi_data_allocated = true;

	mspi->spi = spi;
	mspi->inter_block_delay_bytes =
		SPI_DEFAULT_INTER_BLOCK_DELAY_NANO_S /
		((SPI_CLK_PERIOD_NANO_S(mspi->spi->max_speed_hz) * 8));

	morse_spi_reset_base_address(mspi);

	mutex_init(&mspi->lock);
	mutex_init(&mspi->bus_lock);
	spi_set_drvdata(spi, mors);

	if (enable_ext_xtal_init) {
		/* Under usual init the morse chip series for a SPI device is derived
		 * from the compatible string and the config is set and validated
		 * as part of `morse_chip_cfg_set_and_validate()`.
		 *
		 * When the chip requires external XTAL init, reading registers will not be
		 * possible until the XTAL init process has completed. Due to this, assume the
		 * device is a MM610x chip series to enable external XTAL booting.
		 *
		 * External XTAL delays must be enabled prior to attempting SDIO to SPI
		 * (CMD63) init sequence.
		 */
		ret = morse_chip_cfg_init(mors, MM6108A2_ID);
		if (ret) {
			MORSE_SPI_ERR(mors, "morse_chip_cfg_init failed: %d\n", ret);
			goto err_exit;
		}
		if (mors->cfg->enable_ext_xtal_delay)
			mors->cfg->enable_ext_xtal_delay(mors, true);
	}

	/* setting gpio pin configs from device tree */
	if (morse_of_probe(&spi->dev, &gpios, morse_spi_of_match) < 0)
		goto err_exit;

	if (gpios.reset < 0) {
		MORSE_SPI_ERR(mors, "Required property reset-gpios not found in device tree\n");
		goto err_exit;
	}

	if (gpios.spi_irq < 0) {
		MORSE_SPI_ERR(mors, "Required property spi-irq-gpios not found in device tree\n");
		goto err_exit;
	}
	reset_gpio = gpios.reset;

	if (!morse_hw_should_reattach())
		morse_spi_reset(reset_gpio, spi);

	/* spi init */
#if KERNEL_VERSION(6, 1, 21) <= LINUX_VERSION_CODE
	/* Enable flag SPI_CONTROLLER_ENABLE_CS_GPIOD for GPIO descriptor interface support in
	 * handling chip select (in SPI bus driver). Required starting from 6.1 kernel.
	 * This flag enables following changes in SPI bus driver:
	 * 1. Do not set SPI_CS_HIGH by default during setup.
	 * 2. Invert GPIO polarity in the spi_set_cs function when SPI mode is set to SPI_CS_HIGH.
	 */
#ifdef SPI_CONTROLLER_ENABLE_CS_GPIOD
	spi->controller->flags |= SPI_CONTROLLER_ENABLE_CS_GPIOD;
#elif defined(SPI_CONTROLLER_GPIO_SS)
	spi->controller->flags |= SPI_CONTROLLER_GPIO_SS;
#else
#warning "SPI_CONTROLLER_ENABLE_CS_GPIOD macro not defined"
#endif
#endif
	morse_spi_xfer_init(mspi);
	if (spi_rx_lshift_bits > 0 && spi_rx_lshift_bits <= 7)
		spi_rx_shift_active = spi_rx_lshift_bits;
	if (!is_rk3288)
		morse_spi_initsequence(mspi);

	/*
	 * Give enough time for chip to init, Max 3 attempts to init the chip.
	 * Morse chip requires few bytes to be written after CMD63 to get it
	 * to active state. DO NOT CHANGE THIS INIT
	 */
	for (i = 0; i < 3; i++) {
		/* init sequence for morse chip argument is 32 bit 0s */
		ret = morse_spi_cmd(mspi, SD_IO_MORSE_INIT, 0x00000000);
		if (!ret)
			break;
		MORSE_SPI_DBG(mors, "%s: SD_IO_RESET\n", __func__);
		morse_spi_cmd(mspi, SD_IO_RESET, 0x00000000);
	}

	if (ret) {
		MORSE_SPI_ERR(mors, "%s: failed to init SPI with CMD63 (ret:%d)\n", __func__, ret);
		goto err_exit;
	}

	/* Digital reset the chip now if external (host) xtal initialisation is required */
	if (enable_ext_xtal_init) {
		MORSE_SPI_DBG(mors, "Resetting chip early for external xtal init");
		mors->cfg->digital_reset(mors);
	}

	ret = morse_chip_cfg_set_and_validate(mors, mors_chip_series);
	if (ret) {
		MORSE_SPI_ERR(mors, "morse_chip_cfg_set_and_validate failed: %d\n", ret);
		goto err_exit;
	}
	MORSE_SPI_INFO(mors, "Morse Micro SPI device found, chip ID=0x%04x\n", mors->chip_id);

	mors->cfg->gpios = gpios;

	morse_spi_config_burst_mode(mors, false);

	mors->board_serial = serial;
	MORSE_SPI_INFO(mors, "Board serial: %s\n", mors->board_serial);

	/* OTP BXW check is done only for MM610x */
	if (enable_otp_check && !is_otp_xtal_wait_supported(mors)) {
		MORSE_SPI_ERR(mors, "OTP check failed\n");
		ret = -EIO;
		goto err_exit;
	}

#ifdef CONFIG_MORSE_USER_ACCESS
	morse_spi_uaccess = uaccess_alloc();
	uaccess_allocated = true;
	if (IS_ERR(morse_spi_uaccess)) {
		MORSE_PR_ERR(FEATURE_ID_SPI, "uaccess_alloc() failed\n");
		ret = PTR_ERR(morse_spi_uaccess);
		goto err_exit;
	}
	ret = uaccess_init(morse_spi_uaccess);
	if (ret) {
		MORSE_PR_ERR(FEATURE_ID_SPI, "uaccess_init() failed: %d\n", ret);
		goto err_exit;
	}

	ret = uaccess_device_register(mors, morse_spi_uaccess, &spi->dev);
	uaccess_registered = true;
	if (ret) {
		MORSE_SPI_ERR(mors, "uaccess_device_register() failed: %d\n", ret);
		goto err_exit;
	}
#endif

	mutex_lock(&mors->lock);
	ret = morse_firmware_prepare(mors, reset_hw, morse_hw_should_reattach());
	mutex_unlock(&mors->lock);

	if (ret == -EALREADY)
		attach = true;
	else if (ret)
		goto err_exit;

	morse_hw_set_state(mors, MORSE_HW_STATE_ON);
	/*
	 * Now that a valid chip id has been found, let's enable burst mode.
	 * The function below will check if burst mode is supported and if so, enable it.
	 * A NULL check is also performed to make sure the chips that don't have this will
	 * work with the default inter block delay.
	 */
	morse_spi_config_burst_mode(mors, true);

	MORSE_SPI_INFO(mors, "clock=%d MHz, delay bytes=%d, max block count=%d\n",
		       spi->max_speed_hz / 1000000,
		       mspi->inter_block_delay_bytes,
		       mspi->max_block_count);

	if (morse_test_mode_is_interactive(test_mode)) {
		mors->chip_wq = create_singlethread_workqueue("MorseChipIfWorkQ");
		if (!mors->chip_wq) {
			MORSE_SPI_ERR(mors,
				      "create_singlethread_workqueue(MorseChipIfWorkQ) failed\n");
			ret = -ENOMEM;
			goto err_exit;
		}
		mors->net_wq = create_singlethread_workqueue("MorseNetWorkQ");
		if (!mors->net_wq) {
			MORSE_SPI_ERR(mors,
				      "create_singlethread_workqueue(MorseNetWorkQ) failed\n");
			ret = -ENOMEM;
			goto err_exit;
		}
		ret = mors->cfg->ops->init(mors);
		if (ret) {
			MORSE_SPI_ERR(mors, "chip_if_init failed: %d\n", ret);
			goto err_exit;
		}
		if_initiated = true;

		ret = morse_firmware_parse_extended_host_table(mors);
		if (ret) {
			MORSE_SPI_ERR(mors, "failed to parse extended host table: %d\n", ret);
			goto err_exit;
		}
	}

	ret = morse_ps_init(mors);
	if (ret) {
		MORSE_SPI_ERR(mors, "morse_ps_init failed: %d\n", ret);
		goto err_exit;
	}
	ps_initiated = true;

	/* Enable SPI interrupts before callng ieee80211_register_hw() or morse_wiphy_register */
	ret = morse_spi_setup_irq(mspi);
	irq_enabled = true;
	if (ret) {
		MORSE_SPI_ERR(mors, "morse_spi_setup_irq() failed: %d\n", ret);
		goto err_exit;
	}

	if (morse_test_mode_is_interactive(test_mode)) {
		ret = morse_mac_health_check_init(mors);
		if (ret) {
			MORSE_SPI_ERR(mors, "morse_mac_health_check_init failed %d\n", ret);
			goto err_exit;
		}
		health_check_init_done = true;

		if (attach) {
			u32 attach_cfg = morse_mac_get_attach_config();

			ret = morse_hw_attach(mors, attach_cfg);
			if (ret) {
				attach_failed = true;
				goto err_exit;
			}
		}

		ret = morse_mac_register(mors);
		if (ret) {
			MORSE_SPI_ERR(mors, "morse_mac_register failed: %d\n", ret);
			goto err_exit;
		}
	}

#ifdef CONFIG_MORSE_ENABLE_TEST_MODES
	if (test_mode == MORSE_CONFIG_TEST_MODE_BUS)
		ret = morse_bus_test(mors, "SPI");

	if (test_mode == MORSE_CONFIG_TEST_MODE_BUS_PROFILE) {
		morse_bus_throughput_profiler(mors);
		morse_spi_disable_irq(mspi);
	}
#endif

	/* Report an error if boot completed successfully but the firmware is in failsafe mode */
	if (mors->firmware_flags & MORSE_FW_FLAGS_FAILSAFE_MODE)
		dev_err(&spi->dev, "Chip started in failsafe mode\n");

	return ret;

err_exit:
	if (health_check_init_done)
		morse_mac_health_check_finish(mors);
	if (irq_enabled)
		morse_spi_remove_irq(mspi);
	if (ps_initiated)
		morse_ps_finish(mors);
	if (if_initiated)
		mors->cfg->ops->finish(mors);
	if (mors && mors->net_wq) {
		flush_workqueue(mors->net_wq);
		destroy_workqueue(mors->net_wq);
	}
	if (mors && mors->chip_wq) {
		flush_workqueue(mors->chip_wq);
		destroy_workqueue(mors->chip_wq);
	}
#ifdef CONFIG_MORSE_USER_ACCESS
	if (uaccess_registered)
		uaccess_device_unregister(mors);
	if (uaccess_allocated) {
		morse_spi_disable_irq(mspi);
		uaccess_cleanup(morse_spi_uaccess);
		morse_spi_uaccess = NULL;
	}
#endif
	if (mspi_data_allocated)
		kfree(mspi->data);
	if (sysfs_init)
		morse_sysfs_finish(mors);
	if (mors)
		morse_mac_destroy(mors);

	if (attach_failed) {
		pr_err("%s: Reattach failed - resetting chip\n", __func__);
		morse_spi_reset(reset_gpio, spi);
	}

	pr_err("%s: probe failed (ret:%d)\n", __func__, ret);
	return ret;
}

/* Register as SPI protocol driver */
static struct spi_driver morse_spi_driver = {
	.driver = {
		   .name = "morse_spi",
		   .owner = THIS_MODULE,
		   .of_match_table = of_match_ptr(morse_spi_of_match),
		    },
	.id_table = morse_device_ids,
	.probe = morse_spi_probe,
	.remove = morse_spi_remove,
};

#define JTAG_TRST_DEASSERT_DELAY_MIN	(50000)
#define JTAG_TRST_DEASSERT_DELAY_MAX	(100000)
#define RK3288_PIN_RST			(165)
#define RK3288_PIN_JTRST		(17)
#define RK3288_PIN_PWR			(251)
#define RK3288_PIN_CLK			(254)
#define RK3288_PIN_CS			(255)
#define RK3288_PIN_MOSI			(257)
#define GPIO_SLEEP_MIN			(25000)
#define GPIO_SLEEP_MAX			(30000)

static const char *morse_spi_gpio_pin_desc(int pin)
{
	switch (pin) {
	case RK3288_PIN_CS:
		return "CS";
	case RK3288_PIN_CLK:
		return "CLK";
	case RK3288_PIN_MOSI:
		return "MOSI";
	case RK3288_PIN_JTRST:
		return "JTRST";
	case RK3288_PIN_RST:
		return "RST";
	default:
		return "Unknown";
	}
}

static void morse_spi_gpio_pin_init(unsigned int pin)
{
	int ret;

	ret = gpio_request_one(pin, GPIOF_OUT_INIT_HIGH, morse_spi_gpio_pin_desc(pin));
	if (ret < 0) {
		MORSE_PR_ERR(FEATURE_ID_SPI,
			     "%s: failed to acquire pin %d - ret %d\n", __func__, pin, ret);
		return;
	}

	if (!gpio_is_valid(pin)) {
		MORSE_PR_ERR(FEATURE_ID_SPI,
			     "%s: pin %d is not valid\n", __func__, pin);
		return;
	}

	if (gpio_direction_output(pin, 0) != 0) {
		MORSE_PR_ERR(FEATURE_ID_SPI,
			     "%s: failed to set dir for pin %d\n", __func__, pin);
		return;
	}
}

static void morse_spi_gpio_set(unsigned int pin, int val)
{
	usleep_range(GPIO_SLEEP_MIN, GPIO_SLEEP_MAX);

	if (gpio_get_value_cansleep(pin) == val) {
		MORSE_PR_ERR(FEATURE_ID_SPI,
			     "%s: pin %d already set to %d\n", __func__, pin, val);
		return;
	}

	gpio_set_value_cansleep(pin, val);

	if (pin != RK3288_PIN_RST && gpio_get_value_cansleep(pin) != val) {
		MORSE_PR_ERR(FEATURE_ID_SPI,
			     "%s: failed to set pin %d to %d\n", __func__, pin, val);
		return;
	}
}

/**
 * morse_spi_early_initsequence() - Initialisation sequence performed prior to probe.
 *
 * See morse_spi_initsequence for an explanation of the init sequence.
 *
 * Some Rockchip devices do not support setting SPI_CS_HIGH, so this operation must be done via
 * direct manipulation of the GPIO pins before this and the spi-rockchip drivers are loaded (which
 * disables direct GPIO pin manipulation).

 * This driver must be loaded before the spi-rockchip driver.
 *
 * Mileage may vary with other Rockchip devices.
 */
static void morse_spi_early_initsequence(void)
{
	int i;

	morse_spi_gpio_pin_init(RK3288_PIN_RST);
	morse_spi_gpio_pin_init(RK3288_PIN_JTRST);
	morse_spi_gpio_pin_init(RK3288_PIN_CS);
	morse_spi_gpio_pin_init(RK3288_PIN_MOSI);
	morse_spi_gpio_pin_init(RK3288_PIN_CLK);

	morse_spi_gpio_set(RK3288_PIN_RST, 1);
	morse_spi_gpio_set(RK3288_PIN_JTRST, 0);
	usleep_range(JTAG_TRST_DEASSERT_DELAY_MIN, JTAG_TRST_DEASSERT_DELAY_MAX);
	morse_spi_gpio_set(RK3288_PIN_JTRST, 1);
	morse_spi_gpio_set(RK3288_PIN_CS, 1);
	morse_spi_gpio_set(RK3288_PIN_MOSI, 1);

	for (i = 0; i < 74; i++) {
		morse_spi_gpio_set(RK3288_PIN_CLK, 1);
		morse_spi_gpio_set(RK3288_PIN_CLK, 0);
	}

	gpio_free(RK3288_PIN_CS);
	gpio_free(RK3288_PIN_MOSI);
	gpio_free(RK3288_PIN_RST);
	gpio_free(RK3288_PIN_JTRST);
	gpio_free(RK3288_PIN_CLK);
}

int __init morse_spi_init(void)
{
	int ret;

	BUILD_BUG_ON(SPI_COMMAND_BUF_SIZE < SPI_COMMAND_SIZE);
	BUILD_BUG_ON(SPI_COMMAND_BUF_SIZE >= MM610X_BUF_SIZE);

	ret = spi_register_driver(&morse_spi_driver);
	if (ret) {
		MORSE_PR_ERR(FEATURE_ID_SPI, "%s: failed - ret=%d\n", __func__, ret);
		return ret;
	}

	if (is_rk3288)
		morse_spi_early_initsequence();

	return 0;
}

void __exit morse_spi_exit(void)
{
	spi_unregister_driver(&morse_spi_driver);
}
