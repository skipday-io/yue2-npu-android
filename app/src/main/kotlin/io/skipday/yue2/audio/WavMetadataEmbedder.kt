package io.skipday.yue2.audio

import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets

/**
 * Lightweight, zero-dependency WAV metadata embedder.
 * Appends both:
 *  1) RIFF LIST/INFO chunk (INAM, IART, ICMT) for standard WAV tools
 *  2) RIFF "id3 " chunk containing an ID3v2.3 tag with TIT2 (title), TPE1 (artist/style),
 *     TALB (album), TCON (genre), and USLT (unsynchronized lyrics) in UTF-16.
 */
object WavMetadataEmbedder {
    private const val TAG = "WavMetadataEmbedder"

    fun embedMetadata(
        wavFile: File,
        title: String,
        artist: String,
        lyrics: String,
        album: String = "Alunan Studio",
        comment: String = "",
    ): Boolean {
        if (!wavFile.exists() || wavFile.length() < 44L) return false
        return try {
            val listChunk = buildListInfoChunk(
                title = title,
                artist = artist,
                comment = comment.ifBlank { lyrics.take(512) },
            )
            val id3Chunk = buildId3RiffChunk(
                title = title,
                artist = artist,
                album = album,
                lyrics = lyrics,
            )

            RandomAccessFile(wavFile, "rw").use { raf ->
                // Validate RIFF/WAVE header
                val header = ByteArray(12)
                raf.seek(0L)
                if (raf.read(header) != 12) return false
                val riff = String(header, 0, 4, StandardCharsets.US_ASCII)
                val wave = String(header, 8, 4, StandardCharsets.US_ASCII)
                if (riff != "RIFF" || wave != "WAVE") return false

                // Seek to EOF; pad to even boundary per RIFF spec before appending chunks
                var eof = raf.length()
                raf.seek(eof)
                if (eof % 2L != 0L) {
                    raf.write(0)
                    eof++
                }

                raf.write(listChunk)
                raf.write(id3Chunk)

                val newFileLen = raf.length()
                val riffSize = (newFileLen - 8L).toInt()
                raf.seek(4L)
                raf.write(int32LE(riffSize))
                raf.fd.sync()
            }
            true
        } catch (t: Throwable) {
            Log.e(TAG, "Failed embedding WAV metadata", t)
            false
        }
    }

    private fun buildListInfoChunk(title: String, artist: String, comment: String): ByteArray {
        val body = ByteArrayOutputStream()
        body.write("INFO".toByteArray(StandardCharsets.US_ASCII))

        fun addSubChunk(fourCc: String, value: String) {
            val clean = value.trim()
            if (clean.isEmpty()) return
            val bytes = clean.toByteArray(StandardCharsets.UTF_8)
            val dataLen = bytes.size + 1 // null-terminated
            body.write(fourCc.toByteArray(StandardCharsets.US_ASCII))
            body.write(int32LE(dataLen))
            body.write(bytes)
            body.write(0)
            if (dataLen % 2 != 0) body.write(0)
        }

        addSubChunk("INAM", title)
        addSubChunk("IART", artist)
        addSubChunk("ISFT", "Alunan Android (YuE2-3B)")
        addSubChunk("ICMT", comment)

        val payload = body.toByteArray()
        val out = ByteArrayOutputStream()
        out.write("LIST".toByteArray(StandardCharsets.US_ASCII))
        out.write(int32LE(payload.size))
        out.write(payload)
        if (payload.size % 2 != 0) out.write(0)
        return out.toByteArray()
    }

    private fun buildId3RiffChunk(
        title: String,
        artist: String,
        album: String,
        lyrics: String,
    ): ByteArray {
        val frames = ByteArrayOutputStream()
        if (title.isNotBlank()) frames.write(buildTextFrame("TIT2", title.trim()))
        if (artist.isNotBlank()) frames.write(buildTextFrame("TPE1", artist.trim()))
        if (album.isNotBlank()) frames.write(buildTextFrame("TALB", album.trim()))
        if (lyrics.isNotBlank()) frames.write(buildUsltFrame(lyrics.trim()))

        val frameBytes = frames.toByteArray()
        val id3Tag = ByteArrayOutputStream()
        // ID3v2.3.0 header (10 bytes): "ID3" + ver 0x03 0x00 + flags 0x00 + synchsafe size (4 bytes)
        id3Tag.write("ID3".toByteArray(StandardCharsets.US_ASCII))
        id3Tag.write(0x03)
        id3Tag.write(0x00)
        id3Tag.write(0x00)
        id3Tag.write(synchsafeInt32(frameBytes.size))
        id3Tag.write(frameBytes)

        val tagBytes = id3Tag.toByteArray()
        val out = ByteArrayOutputStream()
        out.write("id3 ".toByteArray(StandardCharsets.US_ASCII))
        out.write(int32LE(tagBytes.size))
        out.write(tagBytes)
        if (tagBytes.size % 2 != 0) out.write(0)
        return out.toByteArray()
    }

    private fun buildTextFrame(frameId: String, text: String): ByteArray {
        // Encoding 0x01 = UTF-16 with BOM (UTF-16LE + 0xFF 0xFE)
        val payload = ByteArrayOutputStream()
        payload.write(0x01)
        payload.write(0xFF)
        payload.write(0xFE)
        payload.write(text.toByteArray(StandardCharsets.UTF_16LE))
        val body = payload.toByteArray()

        val out = ByteArrayOutputStream()
        out.write(frameId.toByteArray(StandardCharsets.US_ASCII))
        out.write(int32BE(body.size))
        out.write(0x00)
        out.write(0x00)
        out.write(body)
        return out.toByteArray()
    }

    private fun buildUsltFrame(lyrics: String): ByteArray {
        // USLT payload:
        //  1 byte encoding (0x01 = UTF-16 w/ BOM)
        //  3 bytes language ("eng")
        //  content descriptor (empty UTF-16LE + BOM + null terminator: FF FE 00 00)
        //  lyrics text (UTF-16LE + BOM)
        val payload = ByteArrayOutputStream()
        payload.write(0x01)
        payload.write("eng".toByteArray(StandardCharsets.US_ASCII))
        payload.write(0xFF)
        payload.write(0xFE)
        payload.write(0x00)
        payload.write(0x00)
        payload.write(0xFF)
        payload.write(0xFE)
        payload.write(lyrics.toByteArray(StandardCharsets.UTF_16LE))
        val body = payload.toByteArray()

        val out = ByteArrayOutputStream()
        out.write("USLT".toByteArray(StandardCharsets.US_ASCII))
        out.write(int32BE(body.size))
        out.write(0x00)
        out.write(0x00)
        out.write(body)
        return out.toByteArray()
    }

    private fun int32LE(v: Int): ByteArray =
        ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array()

    private fun int32BE(v: Int): ByteArray =
        ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(v).array()

    private fun synchsafeInt32(v: Int): ByteArray = byteArrayOf(
        ((v shr 21) and 0x7F).toByte(),
        ((v shr 14) and 0x7F).toByte(),
        ((v shr 7) and 0x7F).toByte(),
        (v and 0x7F).toByte(),
    )
}
