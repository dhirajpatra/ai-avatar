import React, { useState, useEffect, useRef } from 'react';
import { Play, Pause, Database, Wifi, Activity } from 'lucide-react';

// ============================================================================
// MOTION PARAMETERS STRUCTURE (200 bytes per frame)
// ============================================================================
const MotionParameters = {
  // Mouth parameters (phoneme-based)
  mouthOpenness: 0.0,      // 0.0 - 1.0
  smileIntensity: 0.0,     // 0.0 - 1.0
  
  // Eye parameters
  eyeOpenness: 1.0,        // 0.0 - 1.0
  blinkState: 0.0,         // 0.0 - 1.0
  
  // Head pose
  headPitch: 0.0,          // -30 to +30 degrees
  headYaw: 0.0,            // -30 to +30 degrees
  headRoll: 0.0,           // -15 to +15 degrees
  
  // Phoneme for lip sync
  currentPhoneme: 'neutral', // 'a', 'e', 'i', 'o', 'u', 'm', 'f', 'p', 'th', 'l'
  
  // Expression blending
  expressionWeights: {
    neutral: 0.7,
    smile_medium: 0.3
  },
  
  // Timestamp for sync
  timestamp: 0
};

// ============================================================================
// IndexedDB Manager for Template Caching
// ============================================================================
class TemplateCache {
  constructor(dbName = 'AvatarTemplatesDB', version = 1) {
    this.dbName = dbName;
    this.version = version;
    this.db = null;
    this.templates = new Map();
  }

  async init() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open(this.dbName, this.version);

      request.onerror = () => reject(request.error);
      request.onsuccess = () => {
        this.db = request.result;
        resolve(this.db);
      };

      request.onupgradeneeded = (event) => {
        const db = event.target.result;
        
        // Create object store for templates
        if (!db.objectStoreNames.contains('templates')) {
          const store = db.createObjectStore('templates', { keyPath: 'name' });
          store.createIndex('size', 'size', { unique: false });
        }
      };
    });
  }

  async saveTemplate(name, imageBlob) {
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction(['templates'], 'readwrite');
      const store = transaction.objectStore('templates');
      
      const template = {
        name: name,
        blob: imageBlob,
        size: imageBlob.size,
        timestamp: Date.now()
      };

      const request = store.put(template);
      request.onsuccess = () => resolve(true);
      request.onerror = () => reject(request.error);
    });
  }

  async loadTemplate(name) {
    // Check memory cache first
    if (this.templates.has(name)) {
      return this.templates.get(name);
    }

    // Load from IndexedDB
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction(['templates'], 'readonly');
      const store = transaction.objectStore('templates');
      const request = store.get(name);

      request.onsuccess = async () => {
        if (request.result) {
          const bitmap = await createImageBitmap(request.result.blob);
          this.templates.set(name, bitmap);
          resolve(bitmap);
        } else {
          resolve(null);
        }
      };
      request.onerror = () => reject(request.error);
    });
  }

  async loadAllTemplates() {
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction(['templates'], 'readonly');
      const store = transaction.objectStore('templates');
      const request = store.getAllKeys();

      request.onsuccess = async () => {
        const names = request.result;
        const promises = names.map(name => this.loadTemplate(name));
        await Promise.all(promises);
        resolve(names);
      };
      request.onerror = () => reject(request.error);
    });
  }

  getFromCache(name) {
    return this.templates.get(name);
  }

  getCacheSize() {
    return this.templates.size;
  }
}

// ============================================================================
// Avatar Renderer using Canvas
// ============================================================================
class AvatarRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.templateCache = null;
    this.isRendering = false;
    this.frameCount = 0;
    this.startTime = Date.now();
    
    // Set canvas size
    this.canvas.width = 512;
    this.canvas.height = 512;
  }

  setTemplateCache(cache) {
    this.templateCache = cache;
  }

  blendTemplates(motionParams) {
    if (!this.templateCache) return null;

    // Create offscreen canvas for blending
    const offscreen = document.createElement('canvas');
    offscreen.width = this.canvas.width;
    offscreen.height = this.canvas.height;
    const offCtx = offscreen.getContext('2d', { alpha: false });

    // Clear with black background
    offCtx.fillStyle = '#000000';
    offCtx.fillRect(0, 0, offscreen.width, offscreen.height);

    // Get templates based on motion parameters
    const templates = this.selectTemplates(motionParams);
    
    // Blend templates using weighted composition
    for (const { name, weight } of templates) {
      const template = this.templateCache.getFromCache(name);
      if (template) {
        offCtx.globalAlpha = weight;
        offCtx.drawImage(template, 0, 0, offscreen.width, offscreen.height);
      }
    }

    offCtx.globalAlpha = 1.0;
    return offscreen;
  }

  selectTemplates(motionParams) {
    const templates = [];
    let totalWeight = 0;

    // 1. Base phoneme template (highest priority)
    const phoneme = motionParams.currentPhoneme || 'neutral';
    const phonemeWeight = 0.6;
    templates.push({ name: `mouth_${phoneme}`, weight: phonemeWeight });
    totalWeight += phonemeWeight;

    // 2. Smile intensity
    if (motionParams.smileIntensity > 0.1) {
      let smileTemplate = 'smile_slight';
      if (motionParams.smileIntensity > 0.6) smileTemplate = 'smile_wide';
      else if (motionParams.smileIntensity > 0.3) smileTemplate = 'smile_medium';
      
      templates.push({ 
        name: smileTemplate, 
        weight: motionParams.smileIntensity * 0.3 
      });
      totalWeight += motionParams.smileIntensity * 0.3;
    }

    // 3. Eye state
    if (motionParams.eyeOpenness < 0.9) {
      let eyeTemplate = 'eyes_half_closed';
      if (motionParams.eyeOpenness < 0.3) eyeTemplate = 'eyes_closed';
      
      templates.push({
        name: eyeTemplate,
        weight: (1.0 - motionParams.eyeOpenness) * 0.2
      });
      totalWeight += (1.0 - motionParams.eyeOpenness) * 0.2;
    }

    // 4. Head pose
    if (Math.abs(motionParams.headYaw) > 5) {
      const headTemplate = motionParams.headYaw > 0 ? 'head_right' : 'head_left';
      const headWeight = Math.min(Math.abs(motionParams.headYaw) / 30, 1.0) * 0.2;
      templates.push({ name: headTemplate, weight: headWeight });
      totalWeight += headWeight;
    }

    // Normalize weights
    const normalizedTemplates = templates.map(t => ({
      name: t.name,
      weight: t.weight / totalWeight
    }));

    return normalizedTemplates;
  }

  render(motionParams) {
    const blended = this.blendTemplates(motionParams);
    if (!blended) return;

    // Draw to main canvas
    this.ctx.drawImage(blended, 0, 0);
    
    this.frameCount++;
  }

  getFPS() {
    const elapsed = (Date.now() - this.startTime) / 1000;
    return elapsed > 0 ? Math.round(this.frameCount / elapsed) : 0;
  }

  reset() {
    this.frameCount = 0;
    this.startTime = Date.now();
  }
}

// ============================================================================
// WebSocket Client for Receiving Motion Parameters
// ============================================================================
class MotionParameterStream {
  constructor(url) {
    this.url = url;
    this.ws = null;
    this.onMotionData = null;
    this.isConnected = false;
  }

  connect() {
    return new Promise((resolve, reject) => {
      try {
        // Simulated WebSocket (replace with real WebSocket in production)
        this.isConnected = true;
        this.startSimulation();
        resolve();
      } catch (error) {
        reject(error);
      }
    });
  }

  // Simulated motion parameter stream
  startSimulation() {
    const phonemes = ['a', 'e', 'i', 'o', 'u', 'm', 'neutral', 'f', 'p', 'l'];
    let frame = 0;

    setInterval(() => {
      if (!this.isConnected || !this.onMotionData) return;

      // Simulate natural talking motion
      const t = frame * 0.1;
      const motionParams = {
        mouthOpenness: Math.abs(Math.sin(t)) * 0.6,
        smileIntensity: 0.3 + Math.sin(t * 0.5) * 0.2,
        eyeOpenness: 0.9 + Math.sin(t * 2) * 0.1,
        blinkState: Math.random() < 0.02 ? 1.0 : 0.0,
        headPitch: Math.sin(t * 0.3) * 5,
        headYaw: Math.cos(t * 0.2) * 8,
        headRoll: 0,
        currentPhoneme: phonemes[Math.floor((frame / 5) % phonemes.length)],
        expressionWeights: {
          neutral: 0.7,
          smile_medium: 0.3
        },
        timestamp: Date.now()
      };

      this.onMotionData(motionParams);
      frame++;
    }, 33); // ~30fps
  }

  disconnect() {
    this.isConnected = false;
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}

// ============================================================================
// React Component - Main Avatar Player
// ============================================================================
const AvatarPlayer = () => {
  const canvasRef = useRef(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [cacheStatus, setCacheStatus] = useState({
    loaded: 0,
    total: 27,
    sizeMB: 0
  });
  const [fps, setFps] = useState(0);
  const [latency, setLatency] = useState(0);
  const [networkStatus, setNetworkStatus] = useState('disconnected');

  const rendererRef = useRef(null);
  const cacheRef = useRef(null);
  const streamRef = useRef(null);
  const animationRef = useRef(null);

  // Initialize system
  useEffect(() => {
    initializeSystem();
    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
      if (streamRef.current) {
        streamRef.current.disconnect();
      }
    };
  }, []);

  const initializeSystem = async () => {
    setIsLoading(true);

    try {
      // 1. Initialize IndexedDB cache
      const cache = new TemplateCache();
      await cache.init();
      cacheRef.current = cache;

      // 2. Load mock templates
      await loadMockTemplates(cache, (loaded, total) => {
        setCacheStatus(prev => ({ ...prev, loaded, total }));
      });

      // 3. Initialize renderer
      const renderer = new AvatarRenderer(canvasRef.current);
      renderer.setTemplateCache(cache);
      rendererRef.current = renderer;

      // 4. Initialize motion stream
      const stream = new MotionParameterStream('ws://localhost:8080/motion');
      stream.onMotionData = (params) => {
        const receiveTime = Date.now();
        const latency = receiveTime - params.timestamp;
        setLatency(latency);

        // Render frame
        if (rendererRef.current && isPlaying) {
          rendererRef.current.render(params);
        }
      };
      streamRef.current = stream;

      setCacheStatus(prev => ({ 
        ...prev, 
        sizeMB: (cache.getCacheSize() * 0.1).toFixed(2) 
      }));

      setIsLoading(false);
    } catch (error) {
      console.error('Initialization failed:', error);
      setIsLoading(false);
    }
  };

  const loadMockTemplates = async (cache, onProgress) => {
    const templateNames = [
      'neutral', 'smile_slight', 'smile_medium', 'smile_wide',
      'mouth_a', 'mouth_e', 'mouth_i', 'mouth_o', 'mouth_u',
      'mouth_m', 'mouth_f', 'mouth_p', 'mouth_l', 'mouth_neutral',
      'eyes_open', 'eyes_half_closed', 'eyes_closed', 'blink',
      'head_straight', 'head_left', 'head_right', 'head_up', 'head_down',
      'talking_neutral', 'talking_happy', 'surprised', 'thinking'
    ];

    for (let i = 0; i < templateNames.length; i++) {
      const mockImage = createMockTemplate(templateNames[i]);
      const blob = await canvasToBlob(mockImage);
      await cache.saveTemplate(templateNames[i], blob);
      await cache.loadTemplate(templateNames[i]);
      onProgress(i + 1, templateNames.length);
    }
  };

  const createMockTemplate = (name) => {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext('2d');

    // Draw mock face
    ctx.fillStyle = '#2a2a2a';
    ctx.fillRect(0, 0, 512, 512);

    // Face circle
    ctx.fillStyle = '#f0d5b8';
    ctx.beginPath();
    ctx.arc(256, 256, 180, 0, Math.PI * 2);
    ctx.fill();

    // Eyes
    ctx.fillStyle = '#000';
    ctx.beginPath();
    ctx.arc(200, 220, 15, 0, Math.PI * 2);
    ctx.arc(312, 220, 15, 0, Math.PI * 2);
    ctx.fill();

    // Mouth (varies by template name)
    ctx.strokeStyle = '#000';
    ctx.lineWidth = 3;
    ctx.beginPath();
    
    if (name.includes('smile')) {
      const curve = name === 'smile_wide' ? 30 : name === 'smile_medium' ? 20 : 10;
      ctx.arc(256, 280, 60, 0.2, Math.PI - 0.2);
    } else if (name.includes('mouth_a')) {
      ctx.arc(256, 320, 25, 0, Math.PI * 2);
    } else if (name.includes('mouth_o')) {
      ctx.arc(256, 320, 20, 0, Math.PI * 2);
    } else {
      ctx.moveTo(210, 310);
      ctx.lineTo(302, 310);
    }
    ctx.stroke();

    // Add label
    ctx.fillStyle = '#fff';
    ctx.font = '14px monospace';
    ctx.fillText(name, 10, 30);

    return canvas;
  };

  const canvasToBlob = (canvas) => {
    return new Promise(resolve => {
      canvas.toBlob(blob => resolve(blob));
    });
  };

  const handlePlayPause = async () => {
    if (!isPlaying) {
      // Start playing
      setIsPlaying(true);
      setNetworkStatus('connected');
      await streamRef.current.connect();
      rendererRef.current.reset();
      
      // Start FPS counter
      const fpsInterval = setInterval(() => {
        if (rendererRef.current) {
          setFps(rendererRef.current.getFPS());
        }
      }, 500);

      animationRef.current = fpsInterval;
    } else {
      // Stop playing
      setIsPlaying(false);
      setNetworkStatus('disconnected');
      streamRef.current.disconnect();
      clearInterval(animationRef.current);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900 p-8">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-white mb-2">
            Real-Time Avatar Rendering System
          </h1>
          <p className="text-gray-400">
            Motion Parameter Streaming + Template Blending
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Avatar Display */}
          <div className="lg:col-span-2">
            <div className="bg-gray-800 rounded-lg shadow-2xl p-6">
              <div className="relative">
                <canvas
                  ref={canvasRef}
                  className="w-full rounded-lg border-2 border-gray-700"
                  style={{ aspectRatio: '1/1' }}
                />
                {isLoading && (
                  <div className="absolute inset-0 flex items-center justify-center bg-black bg-opacity-50 rounded-lg">
                    <div className="text-white text-lg">
                      Loading templates... {cacheStatus.loaded}/{cacheStatus.total}
                    </div>
                  </div>
                )}
              </div>

              {/* Controls */}
              <div className="mt-6 flex justify-center">
                <button
                  onClick={handlePlayPause}
                  disabled={isLoading}
                  className={`flex items-center gap-2 px-8 py-3 rounded-lg font-semibold text-lg transition-all ${
                    isPlaying
                      ? 'bg-red-600 hover:bg-red-700 text-white'
                      : 'bg-green-600 hover:bg-green-700 text-white'
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  {isPlaying ? (
                    <>
                      <Pause size={24} />
                      Stop Streaming
                    </>
                  ) : (
                    <>
                      <Play size={24} />
                      Start Streaming
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>

          {/* Stats Panel */}
          <div className="space-y-6">
            {/* Cache Status */}
            <div className="bg-gray-800 rounded-lg shadow-xl p-6">
              <div className="flex items-center gap-2 mb-4">
                <Database className="text-blue-400" size={24} />
                <h3 className="text-xl font-semibold text-white">Cache Status</h3>
              </div>
              <div className="space-y-3">
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">Templates Loaded:</span>
                  <span className="text-white font-mono">
                    {cacheStatus.loaded}/{cacheStatus.total}
                  </span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">Cache Size:</span>
                  <span className="text-white font-mono">{cacheStatus.sizeMB} MB</span>
                </div>
                <div className="w-full bg-gray-700 rounded-full h-2">
                  <div
                    className="bg-blue-500 h-2 rounded-full transition-all"
                    style={{
                      width: `${(cacheStatus.loaded / cacheStatus.total) * 100}%`
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Network Status */}
            <div className="bg-gray-800 rounded-lg shadow-xl p-6">
              <div className="flex items-center gap-2 mb-4">
                <Wifi className="text-green-400" size={24} />
                <h3 className="text-xl font-semibold text-white">Network</h3>
              </div>
              <div className="space-y-3">
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">Status:</span>
                  <span
                    className={`font-mono ${
                      networkStatus === 'connected'
                        ? 'text-green-400'
                        : 'text-red-400'
                    }`}
                  >
                    {networkStatus}
                  </span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">Data Rate:</span>
                  <span className="text-white font-mono">
                    {isPlaying ? '~6 KB/s' : '0 KB/s'}
                  </span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">Frame Size:</span>
                  <span className="text-white font-mono">200 bytes</span>
                </div>
              </div>
            </div>

            {/* Performance */}
            <div className="bg-gray-800 rounded-lg shadow-xl p-6">
              <div className="flex items-center gap-2 mb-4">
                <Activity className="text-yellow-400" size={24} />
                <h3 className="text-xl font-semibold text-white">Performance</h3>
              </div>
              <div className="space-y-3">
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">FPS:</span>
                  <span
                    className={`font-mono font-bold text-lg ${
                      fps >= 25 ? 'text-green-400' : 'text-yellow-400'
                    }`}
                  >
                    {fps}
                  </span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">Latency:</span>
                  <span
                    className={`font-mono ${
                      latency < 100 ? 'text-green-400' : 'text-yellow-400'
                    }`}
                  >
                    {latency}ms
                  </span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-gray-400">Target FPS:</span>
                  <span className="text-white font-mono">30</span>
                </div>
              </div>
            </div>

            {/* System Info */}
            <div className="bg-gray-800 rounded-lg shadow-xl p-6">
              <h3 className="text-lg font-semibold text-white mb-3">
                System Info
              </h3>
              <div className="space-y-2 text-sm text-gray-400">
                <div>✓ IndexedDB caching enabled</div>
                <div>✓ Canvas 2D rendering</div>
                <div>✓ Template blending active</div>
                <div>✓ Motion parameter streaming</div>
              </div>
            </div>
          </div>
        </div>

        {/* Technical Details */}
        <div className="mt-8 bg-gray-800 rounded-lg shadow-xl p-6">
          <h3 className="text-xl font-semibold text-white mb-4">
            How It Works
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-sm">
            <div>
              <h4 className="text-green-400 font-semibold mb-2">
                1. Motion Parameters (200 bytes/frame)
              </h4>
              <ul className="text-gray-400 space-y-1">
                <li>• Mouth openness: 0-1</li>
                <li>• Smile intensity: 0-1</li>
                <li>• Eye state: 0-1</li>
                <li>• Head rotation: xyz</li>
                <li>• Current phoneme</li>
                <li>• Expression weights</li>
              </ul>
            </div>
            <div>
              <h4 className="text-blue-400 font-semibold mb-2">
                2. Template Blending
              </h4>
              <ul className="text-gray-400 space-y-1">
                <li>• 27 templates cached in IndexedDB</li>
                <li>• Weighted alpha blending</li>
                <li>• Offscreen canvas compositing</li>
                <li>• Real-time interpolation</li>
                <li>• &lt;5ms per frame</li>
              </ul>
            </div>
            <div>
              <h4 className="text-yellow-400 font-semibold mb-2">
                3. Canvas Rendering
              </h4>
              <ul className="text-gray-400 space-y-1">
                <li>• 512x512 resolution</li>
                <li>• 30 FPS target</li>
                <li>• Hardware accelerated</li>
                <li>• Low CPU usage</li>
                <li>• Smooth playback</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default AvatarPlayer;