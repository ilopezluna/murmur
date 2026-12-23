package com.ilopezluna.murmur.ui

import androidx.compose.material3.AlertDialog
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue

data class LabelTarget(
    val clusterId: String,
    val speakerLabel: String,
    val suggestedName: String?,
)

@Composable
fun LabelSpeakerDialog(
    target: LabelTarget,
    onDismiss: () -> Unit,
    onSave: (String) -> Unit,
) {
    var nameInput by remember(target.clusterId) { mutableStateOf(target.suggestedName ?: "") }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Who spoke? (${target.speakerLabel})") },
        text = {
            OutlinedTextField(
                value = nameInput,
                onValueChange = { nameInput = it },
                label = { Text("Speaker name (e.g. Speaker A)") },
                singleLine = true,
            )
        },
        confirmButton = {
            TextButton(
                onClick = {
                    val chosen = nameInput.trim()
                    if (chosen.isNotEmpty()) {
                        onSave(chosen)
                    }
                },
            ) {
                Text("Save")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel")
            }
        },
    )
}
