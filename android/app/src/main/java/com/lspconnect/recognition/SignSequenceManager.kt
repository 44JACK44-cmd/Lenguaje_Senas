package com.lspconnect.recognition

/**
 * Secuencia incremental de glosas confirmadas, con bloqueo anti-duplicado:
 * una misma clase solo se confirma una vez por segmento hasta que el
 * segmentador habilita un gesto nuevo ([beginNewSegment]).
 * Los métodos son sincronizados: los invoca el hilo de análisis y la UI.
 */
class SignSequenceManager {
    private val _items = mutableListOf<String>()
    private var lockedLabel: String? = null

    val items: List<String> get() = synchronized(this) { _items.toList() }

    @Synchronized
    fun tryConfirm(label: String): Boolean {
        val clean = label.trim()
        if (clean.isEmpty() || clean == lockedLabel) return false
        _items += clean
        lockedLabel = clean
        return true
    }

    @Synchronized
    fun beginNewSegment() { lockedLabel = null }

    @Synchronized
    fun addManual(text: String): Boolean {
        val clean = text.trim()
        if (clean.isEmpty()) return false
        _items += clean
        return true
    }

    @Synchronized
    fun removeLast(): String? = if (_items.isEmpty()) null else _items.removeAt(_items.lastIndex)

    @Synchronized
    fun removeAt(index: Int): Boolean {
        if (index !in _items.indices) return false
        _items.removeAt(index)
        return true
    }

    @Synchronized
    fun editAt(index: Int, text: String): Boolean {
        val clean = text.trim()
        if (clean.isEmpty() || index !in _items.indices) return false
        _items[index] = clean
        return true
    }

    @Synchronized
    fun clear() { _items.clear(); lockedLabel = null }

    @Synchronized
    fun resetLock() { lockedLabel = null }
}
