// Pooltool: x/y on the cloth, z up. Three.js: X/Y/Z, with Y up.
// Preserve handedness: increasing table y points towards negative scene Z.
export function tablePoint(table,x,y,z=0){
  return [x-table.width/2,z,table.length/2-y];
}
export function tableDirection(x,y,z=0){return [x,z,-y];}
export function tableFromWorld(table,x,z){return [x+table.width/2,table.length/2-z];}
