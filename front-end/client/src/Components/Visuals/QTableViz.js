import React from 'react';
import './Visuals.css'; // We will create this next

const QTableViz = ({ data }) => {
  // data should be an array of values (e.g., max Q-value for each state)
  // If no data, we show a dummy grid
  const gridData = data || Array(64).fill(0).map(() => Math.random() * 2 - 1); 

  // Helper to get color based on value (-1 to 1)
  const getColor = (val) => {
      // Red (-1) -> Yellow (0) -> Green (1)
      if (val < 0) {
          const intensity = Math.min(255, Math.abs(val) * 255);
          return `rgb(255, ${255 - intensity}, ${255 - intensity})`; // Red fade
      } else {
          const intensity = Math.min(255, val * 255);
          return `rgb(${255 - intensity}, 255, ${255 - intensity})`; // Green fade
      }
  };

  return (
    <div className="viz-box">
        <h4>Q-TABLE HEATMAP</h4>
        <div className="q-grid">
            {gridData.map((val, idx) => (
                <div 
                    key={idx} 
                    className="q-cell"
                    style={{ backgroundColor: getColor(val) }}
                    title={`State ${idx}: ${val.toFixed(2)}`}
                >
                    {/* Only show number if it's significant */}
                    {Math.abs(val) > 0.1 ? val.toFixed(1) : '.'}
                </div>
            ))}
        </div>
        <div className="viz-legend">
            <span style={{color:'#ffcccc'}}>RED = BAD</span>
            <span style={{color:'#ccffcc'}}>GRN = GOOD</span>
        </div>
    </div>
  );
};

export default QTableViz;
