# Proguard / R8 rules for Light Launcher

-keepattributes *Annotation*
-keepattributes InnerClasses
-keepattributes EnclosingMethod

# Keep Compose Runtime Composable functions
-keepclassmembers class * {
    @androidx.compose.runtime.Composable *;
}

# Keep our app models and activities
-keep class com.example.mynotesapp.** { *; }
