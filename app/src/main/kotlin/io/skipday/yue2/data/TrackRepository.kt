package io.skipday.yue2.data

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class SavedTrack(
    val id: String,
    val title: String,
    val style: String,
    val lyrics: String,
    val abc: String,
    val wavPath: String,
    val durationSec: Float,
    val createdAtMs: Long,
    val backendSummary: String,
    val generationTimeSec: Double,
    val tierId: String,
)

class TrackRepository(private val context: Context) {
    private val prefs = context.getSharedPreferences("yue2_tracks", Context.MODE_PRIVATE)

    fun tracksDir(): File {
        val base = context.getExternalFilesDir(null) ?: context.filesDir
        return File(base, "tracks").apply { mkdirs() }
    }

    fun listTracks(): List<SavedTrack> {
        val raw = prefs.getString("tracks_json", "[]") ?: "[]"
        val arr = JSONArray(raw)
        val out = mutableListOf<SavedTrack>()
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val path = o.optString("wavPath")
            if (File(path).exists()) {
                out.add(
                    SavedTrack(
                        id = o.optString("id"),
                        title = o.optString("title"),
                        style = o.optString("style"),
                        lyrics = o.optString("lyrics"),
                        abc = o.optString("abc"),
                        wavPath = path,
                        durationSec = o.optDouble("durationSec", 0.0).toFloat(),
                        createdAtMs = o.optLong("createdAtMs", 0L),
                        backendSummary = o.optString("backendSummary"),
                        generationTimeSec = o.optDouble("generationTimeSec", 0.0),
                        tierId = o.optString("tierId"),
                    )
                )
            }
        }
        return out.sortedByDescending { it.createdAtMs }
    }

    fun saveTrack(track: SavedTrack) {
        val all = listTracks().toMutableList()
        all.removeAll { it.id == track.id }
        all.add(0, track)
        persist(all)
    }

    fun deleteTrack(track: SavedTrack) {
        File(track.wavPath).delete()
        val all = listTracks().filterNot { it.id == track.id }
        persist(all)
    }

    private fun persist(list: List<SavedTrack>) {
        val arr = JSONArray()
        for (t in list) {
            arr.put(
                JSONObject()
                    .put("id", t.id)
                    .put("title", t.title)
                    .put("style", t.style)
                    .put("lyrics", t.lyrics)
                    .put("abc", t.abc)
                    .put("wavPath", t.wavPath)
                    .put("durationSec", t.durationSec.toDouble())
                    .put("createdAtMs", t.createdAtMs)
                    .put("backendSummary", t.backendSummary)
                    .put("generationTimeSec", t.generationTimeSec)
                    .put("tierId", t.tierId)
            )
        }
        prefs.edit().putString("tracks_json", arr.toString()).apply()
    }
}
