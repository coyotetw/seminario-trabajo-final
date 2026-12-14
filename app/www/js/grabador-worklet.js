// Copia los bloques del micrófono al hilo principal.
class Grabador extends AudioWorkletProcessor {
  process(inputs) {
    const canal = inputs[0]?.[0];
    if (canal) this.port.postMessage(canal.slice(0));
    return true;
  }
}
registerProcessor('grabador', Grabador);
