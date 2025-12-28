import React, { useRef, useEffect } from 'react';

const NeuralNetViz = ({ inputSize = 5, outputSize = 3 }) => {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    let animationFrameId;
    let signalOffset = 0;

    // Architecture Definition
    const layers = [inputSize, 8, 8, outputSize]; // Input -> Hidden -> Hidden -> Output
    const nodeRadius = 6;
    const layerGap = canvas.width / (layers.length - 1);

    // Helper to get node position
    const getNodePos = (layerIndex, nodeIndex, totalNodes) => {
        const x = layerIndex * layerGap + 20; // Padding left
        const ySpacing = canvas.height / (totalNodes + 1);
        const y = (nodeIndex + 1) * ySpacing;
        return { x, y };
    };

    const render = () => {
        // Clear screen with transparent fade for "trails"
        ctx.fillStyle = 'rgba(11, 12, 16, 0.3)';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        // 1. Draw Connections (Synapses)
        signalOffset = (signalOffset + 0.5) % 20; // Animation speed

        for (let l = 0; l < layers.length - 1; l++) {
            for (let i = 0; i < layers[l]; i++) {
                for (let j = 0; j < layers[l+1]; j++) {
                    const start = getNodePos(l, i, layers[l]);
                    const end = getNodePos(l+1, j, layers[l+1]);
                    
                    // Draw Line
                    ctx.beginPath();
                    ctx.moveTo(start.x, start.y);
                    ctx.lineTo(end.x, end.y);
                    ctx.strokeStyle = '#1f2833';
                    ctx.lineWidth = 1;
                    ctx.stroke();

                    // Draw "Signal" Pulse (The Data Flow)
                    // We simulate random signals firing for the "cool factor"
                    if (Math.random() > 0.95) {
                         const grad = ctx.createLinearGradient(start.x, start.y, end.x, end.y);
                         grad.addColorStop(0, "transparent");
                         grad.addColorStop(0.5, "#66fcf1"); // Cyan Pulse
                         grad.addColorStop(1, "transparent");
                         ctx.strokeStyle = grad;
                         ctx.lineWidth = 2;
                         ctx.stroke();
                    }
                }
            }
        }

        // 2. Draw Neurons (Nodes)
        for (let l = 0; l < layers.length; l++) {
            for (let i = 0; i < layers[l]; i++) {
                const pos = getNodePos(l, i, layers[l]);
                
                ctx.beginPath();
                ctx.arc(pos.x, pos.y, nodeRadius, 0, 2 * Math.PI);
                
                // Color Code: Input=White, Hidden=Cyan, Output=Pink
                if (l === 0) ctx.fillStyle = '#fff';
                else if (l === layers.length - 1) ctx.fillStyle = '#ff00de';
                else ctx.fillStyle = '#45a29e';
                
                ctx.fill();
                ctx.strokeStyle = '#000';
                ctx.stroke();
                
                // Glow effect
                ctx.shadowBlur = 10;
                ctx.shadowColor = ctx.fillStyle;
            }
        }
        ctx.shadowBlur = 0; // Reset

        animationFrameId = window.requestAnimationFrame(render);
    };

    render();

    return () => window.cancelAnimationFrame(animationFrameId);
  }, [inputSize, outputSize]);

  return (
    <div className="viz-box">
        <h4>NEURAL ARCHITECTURE</h4>
        <canvas ref={canvasRef} width={360} height={200} style={{width:'100%'}}/>
        <div className="viz-legend">
            <span style={{color:'#fff'}}>● INPUT</span>
            <span style={{color:'#45a29e'}}>● HIDDEN</span>
            <span style={{color:'#ff00de'}}>● ACTION</span>
        </div>
    </div>
  );
};

export default NeuralNetViz;
