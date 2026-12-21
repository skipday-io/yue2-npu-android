package io.skipday.yue2.audio

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

/**
 * Hardware-accelerated WAV -> M4A (AAC-LC 256 kbps) converter using Android's built-in
 * MediaCodec + MediaMuxer, plus pure-Kotlin MP4 metadata atom injection (©nam, ©ART, ©alb, ©lyr)
 * when moov is located at EOF.
 */
object AudioFormatConverter {
    private const val TAG = "AudioFormatConverter"

    fun convertWavToM4a(
        wavFile: File,
        m4aFile: File,
        title: String,
        artist: String,
        lyrics: String,
        album: String = "YuE2-3B Studio",
    ): Boolean {
        if (!wavFile.exists() || wavFile.length() < 44L) return false
        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false

        return try {
            val wavInfo = parseWavHeader(wavFile) ?: return false
            val sampleRate = wavInfo.sampleRate
            val channels = wavInfo.channels
            val bytesPerSample = wavInfo.bitsPerSample / 8
            if (bytesPerSample != 2) return false

            val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, sampleRate, channels).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, 256_000)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 64 * 1024)
            }

            codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            if (m4aFile.exists()) m4aFile.delete()
            muxer = MediaMuxer(m4aFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            var trackIndex = -1
            val bufferInfo = MediaCodec.BufferInfo()

            FileInputStream(wavFile).use { fis ->
                fis.skip(wavInfo.dataOffset.toLong())
                var remaining = wavInfo.dataSize.toLong()
                var totalFramesSent = 0L
                val chunkBuf = ByteArray(16 * 1024)
                var inputDone = false
                var outputDone = false

                while (!outputDone) {
                    if (!inputDone) {
                        val inIdx = codec.dequeueInputBuffer(10_000L)
                        if (inIdx >= 0) {
                            val inBuf = codec.getInputBuffer(inIdx)!!
                            inBuf.clear()
                            val toRead = minOf(chunkBuf.size.toLong(), inBuf.capacity().toLong(), remaining).toInt()
                            val read = if (toRead > 0) fis.read(chunkBuf, 0, toRead) else -1
                            if (read <= 0) {
                                codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                inBuf.put(chunkBuf, 0, read)
                                val ptsUs = (totalFramesSent * 1_000_000L) / sampleRate
                                totalFramesSent += read / (channels * bytesPerSample)
                                remaining -= read
                                codec.queueInputBuffer(inIdx, 0, read, ptsUs, 0)
                            }
                        }
                    }

                    val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                    when {
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            trackIndex = muxer.addTrack(codec.outputFormat)
                            muxer.start()
                            muxerStarted = true
                        }
                        outIdx >= 0 -> {
                            val outBuf = codec.getOutputBuffer(outIdx)!!
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && bufferInfo.size > 0 && muxerStarted) {
                                outBuf.position(bufferInfo.offset)
                                outBuf.limit(bufferInfo.offset + bufferInfo.size)
                                muxer.writeSampleData(trackIndex, outBuf, bufferInfo)
                            }
                            codec.releaseOutputBuffer(outIdx, false)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                outputDone = true
                            }
                        }
                    }
                }
            }

            codec.stop()
            codec.release()
            codec = null
            if (muxerStarted) muxer.stop()
            muxer.release()
            muxer = null

            // Embed MP4 iTunes-style metadata atoms (title, artist, album, lyrics)
            embedMp4MetadataAtEofMoov(m4aFile, title, artist, album, lyrics)
            m4aFile.exists() && m4aFile.length() > 1024L
        } catch (t: Throwable) {
            Log.e(TAG, "convertWavToM4a failed", t)
            m4aFile.delete()
            false
        } finally {
            try { codec?.release() } catch (_: Throwable) {}
            try { muxer?.release() } catch (_: Throwable) {}
        }
    }

    private data class WavHeaderInfo(
        val sampleRate: Int,
        val channels: Int,
        val bitsPerSample: Int,
        val dataOffset: Int,
        val dataSize: Int,
    )

    private fun parseWavHeader(file: File): WavHeaderInfo? {
        return RandomAccessFile(file, "r").use { raf ->
            val hdr = ByteArray(12)
            if (raf.read(hdr) != 12) return null
            var pos = 12L
            var sampleRate = 48000
            var channels = 2
            var bitsPerSample = 16
            var dataOffset = -1
            var dataSize = 0
            val len = raf.length()
            val chunkHdr = ByteArray(8)

            while (pos + 8 <= len) {
                raf.seek(pos)
                if (raf.read(chunkHdr) != 8) break
                val id = String(chunkHdr, 0, 4, StandardCharsets.US_ASCII)
                val size = ByteBuffer.wrap(chunkHdr, 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
                if (id == "fmt " && size >= 16) {
                    val fmt = ByteArray(16)
                    raf.read(fmt)
                    val bb = ByteBuffer.wrap(fmt).order(ByteOrder.LITTLE_ENDIAN)
                    bb.short // audioFormat
                    channels = bb.short.toInt()
                    sampleRate = bb.int
                    bb.int // byteRate
                    bb.short // blockAlign
                    bitsPerSample = bb.short.toInt()
                } else if (id == "data") {
                    dataOffset = (pos + 8).toInt()
                    dataSize = size.coerceAtMost((len - (pos + 8)).toInt())
                    break
                }
                pos += 8L + size + (size and 1)
            }
            if (dataOffset < 0 || dataSize <= 0) null
            else WavHeaderInfo(sampleRate, channels, bitsPerSample, dataOffset, dataSize)
        }
    }

    /**
     * Safely appends a `udta/meta/ilst` box inside the top-level `moov` box when `moov` is the
     * final box in the MP4 (standard for Android's MediaMuxer), so `mdat` chunk offsets remain untouched.
     */
    private fun embedMp4MetadataAtEofMoov(
        m4aFile: File,
        title: String,
        artist: String,
        album: String,
        lyrics: String,
    ) {
        try {
            RandomAccessFile(m4aFile, "rw").use { raf ->
                val fileLen = raf.length()
                var pos = 0L
                var moovPos = -1L
                var moovSize = 0L
                val boxHdr = ByteArray(8)

                while (pos + 8 <= fileLen) {
                    raf.seek(pos)
                    if (raf.read(boxHdr) != 8) break
                    val size = ByteBuffer.wrap(boxHdr, 0, 4).order(ByteOrder.BIG_ENDIAN).int.toLong() and 0xFFFFFFFFL
                    val type = String(boxHdr, 4, 4, StandardCharsets.ISO_8859_1)
                    if (size < 8) break
                    if (type == "moov") {
                        moovPos = pos
                        moovSize = size
                    }
                    pos += size
                }

                // Only append if moov is at the very end of the file (so stco offsets stay 100% valid)
                if (moovPos < 0L || moovPos + moovSize != fileLen) return

                val udtaBox = buildUdtaBox(title, artist, album, lyrics)
                raf.seek(fileLen)
                raf.write(udtaBox)
                val newMoovSize = (moovSize + udtaBox.size).toInt()
                raf.seek(moovPos)
                raf.write(int32BE(newMoovSize))
                raf.fd.sync()
            }
        } catch (t: Throwable) {
            Log.w(TAG, "Skipping MP4 metadata injection: ${t.message}")
        }
    }

    private fun buildUdtaBox(title: String, artist: String, album: String, lyrics: String): ByteArray {
        val ilstBody = ByteArrayOutputStream()
        fun addTextAtom(atomType: ByteArray, value: String) {
            val clean = value.trim()
            if (clean.isEmpty()) return
            val utf8 = clean.toByteArray(StandardCharsets.UTF_8)
            val dataBody = ByteArrayOutputStream().apply {
                write(int32BE(1)) // UTF-8 text type
                write(int32BE(0)) // locale
                write(utf8)
            }.toByteArray()
            val dataBox = wrapBox("data".toByteArray(StandardCharsets.ISO_8859_1), dataBody)
            ilstBody.write(wrapBox(atomType, dataBox))
        }

        addTextAtom(byteArrayOf(0xA9.toByte(), 'n'.code.toByte(), 'a'.code.toByte(), 'm'.code.toByte()), title)
        addTextAtom(byteArrayOf(0xA9.toByte(), 'A'.code.toByte(), 'R'.code.toByte(), 'T'.code.toByte()), artist)
        addTextAtom(byteArrayOf(0xA9.toByte(), 'a'.code.toByte(), 'l'.code.toByte(), 'b'.code.toByte()), album)
        addTextAtom(byteArrayOf(0xA9.toByte(), 'l'.code.toByte(), 'y'.code.toByte(), 'r'.code.toByte()), lyrics)

        val hdlrBody = ByteArrayOutputStream().apply {
            write(int32BE(0)) // version + flags
            write(int32BE(0)) // pre_defined
            write("mdir".toByteArray(StandardCharsets.ISO_8859_1))
            write("appl".toByteArray(StandardCharsets.ISO_8859_1))
            write(int32BE(0))
            write(int32BE(0))
            write(0)
        }.toByteArray()
        val hdlrBox = wrapBox("hdlr".toByteArray(StandardCharsets.ISO_8859_1), hdlrBody)
        val ilstBox = wrapBox("ilst".toByteArray(StandardCharsets.ISO_8859_1), ilstBody.toByteArray())

        val metaBody = ByteArrayOutputStream().apply {
            write(int32BE(0)) // FullBox version + flags
            write(hdlrBox)
            write(ilstBox)
        }.toByteArray()
        val metaBox = wrapBox("meta".toByteArray(StandardCharsets.ISO_8859_1), metaBody)
        return wrapBox("udta".toByteArray(StandardCharsets.ISO_8859_1), metaBox)
    }

    private fun wrapBox(type: ByteArray, body: ByteArray): ByteArray {
        val out = ByteArrayOutputStream(8 + body.size)
        out.write(int32BE(8 + body.size))
        out.write(type)
        out.write(body)
        return out.toByteArray()
    }

    private fun int32BE(v: Int): ByteArray =
        ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(v).array()
}
