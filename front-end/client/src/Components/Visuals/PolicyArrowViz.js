import React from 'react';
import './Visuals.css';

const PolicyArrowViz = ({ data, width = 4, height = 4 }) => {
  // If data is missing, create a safe fallback (16 zeros for 4x4)
  const actions = data || Array(width * height).fill(0);

  // Map Action Index to Arrow Rotation
  // 0=Left, 1=Down, 2=Right, 3=Up
  const getRotation = (actionIdx) => {
    switch(actionIdx) {
        case 0: return '180deg'; // Left
        case 1: return '90deg';  // Down
        case 2: return '0deg';   // Right
        case 3: return '-90deg'; // Up
        default: return '0deg';
    }
  };

  return (
    <div className="viz-box">
        <h4>POLICY MAP</h4>
        <div 
            className="arrow-grid"
            style={{ 
                // FORCE the grid columns here using inline style
                display: 'grid',
                gridTemplateColumns: `repeat(${width}, 1fr)`,
                gap: '2px',
                width: '200px', // Fixed width to look nice
                height: '200px', // Fixed height square
                margin: '0 auto'
            }}
        >
            {actions.map((action, idx) => (
                <div key={idx} className="arrow-cell">
                    <div 
                        className="arrow-icon"
                        style={{ transform: `rotate(${getRotation(action)})` }}
                    >
                        ➜
                    </div>
                </div>
            ))}
        </div>
    </div>
  );
};

export default PolicyArrowViz;
