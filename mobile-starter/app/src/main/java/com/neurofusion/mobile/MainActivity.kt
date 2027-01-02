package com.neurofusion.mobile

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.net.HttpURLConnection
import java.net.URL

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) { super.onCreate(savedInstanceState); setContent { MaterialTheme { HealthScreen() } } }
}

@Composable
private fun HealthScreen() {
    var backend by remember { mutableStateOf("http://10.0.2.2:8000") }
    var status by remember { mutableStateOf("Not connected") }
    var loading by remember { mutableStateOf(false) }
    Column(Modifier.fillMaxSize().padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("NeuroFusion-AI", style = MaterialTheme.typography.headlineMedium)
        OutlinedTextField(backend, { backend=it }, label={ Text("Backend base URL") }, modifier=Modifier.fillMaxWidth())
        Button(onClick={ loading=true; status="Checking backend..." }, enabled=!loading) { Text("Check backend") }
        LaunchedEffect(loading) { if (loading) { status=try { fetchHealth(backend.trimEnd('/')) } catch(e:Exception) { "Connection failed: ${e.message}" }; loading=false } }
        Text(status)
        Text("Demo starter only. Add secure sign-in and user-scoped API access before production use.", style=MaterialTheme.typography.bodySmall)
    }
}

private suspend fun fetchHealth(baseUrl:String):String = withContext(Dispatchers.IO) {
    val c=(URL("$baseUrl/api/health").openConnection() as HttpURLConnection).apply { requestMethod="GET"; connectTimeout=5000; readTimeout=5000 }
    try { "HTTP ${c.responseCode}: ${c.inputStream.bufferedReader().use { it.readText() }}" } finally { c.disconnect() }
}
