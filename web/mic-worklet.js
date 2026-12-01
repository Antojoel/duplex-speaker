// Runs on the audio thread. Downsamples the (echo-cancelled) mic to 16 kHz mono
// and posts 20 ms Int16 frames (320 samples) plus a level for the meter.
class MicFramer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;            // fractional read position into the input stream
    this.prev = 0;
    this.frame = new Int16Array(320);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // linear-interpolation resampler
    while (this.pos < ch.length) {
      const i = Math.floor(this.pos);
      const f = this.pos - i;
      const a = i === 0 ? this.prev : ch[i - 1];
      const b = ch[i];
      const s = Math.max(-1, Math.min(1, a + (b - a) * f));
      this.frame[this.n++] = s * 32767;
      if (this.n === 320) {
        let sum = 0;
        for (let k = 0; k < 320; k++) sum += (this.frame[k] / 32768) ** 2;
        this.port.postMessage({ pcm: this.frame.buffer, rms: Math.sqrt(sum / 320) }, [this.frame.buffer]);
        this.frame = new Int16Array(320);
        this.n = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    this.prev = ch[ch.length - 1];
    return true;
  }
}
registerProcessor("mic-framer", MicFramer);
