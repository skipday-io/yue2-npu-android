package io.skipday.yue2.data

import android.content.Context

class AppPreferences(context: Context) {
    private val prefs = context.getSharedPreferences("yue2_prefs", Context.MODE_PRIVATE)

    var selectedTierId: String
        get() = prefs.getString("tier_id", "q4_k_m") ?: "q4_k_m"
        set(v) = prefs.edit().putString("tier_id", v).apply()

    var backendPref: Int
        get() = prefs.getInt("backend_pref", 0) // 0=AUTO, 1=NPU, 2=GPU, 3=CPU
        set(v) = prefs.edit().putInt("backend_pref", v).apply()

    var kvType: Int
        get() = prefs.getInt("kv_type", 0) // 0=F16, 1=Q8_0
        set(v) = prefs.edit().putInt("kv_type", v).apply()

    var nThreads: Int
        get() = prefs.getInt("n_threads", 0) // 0=auto
        set(v) = prefs.edit().putInt("n_threads", v).apply()

    var themeMode: Int
        get() = prefs.getInt("theme_mode", 0) // 0=SYSTEM, 1=LIGHT, 2=DARK
        set(v) = prefs.edit().putInt("theme_mode", v).apply()
}
