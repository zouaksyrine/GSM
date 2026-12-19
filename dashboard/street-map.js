// The same data layer and hit testing serve the local and Leaflet views.
function connectStreetMap(m,KX,KY,hideTip) {
  const host = document.querySelector('#streets');
  const button = document.querySelector('#street-toggle');
  const status = document.querySelector('#street-status');
  const local = {draw:m.draw, flyTo:m.flyTo, home:m.home};
  if (!window.L) {
    button.disabled = true;
    status.textContent = 'Street map unavailable. Showing local map.';
    return;
  }

  const street = L.map(host, {
    minZoom:3, maxZoom:16, zoomSnap:0.25, zoomAnimation:false,
    attributionControl:true, maxBounds:[[-80,-180],[80,180]]
  });
  const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>',
    maxZoom:16, noWrap:true, updateWhenIdle:true
  });
  const canvas = L.DomUtil.create('canvas','signal-layer',street.getPane('overlayPane'));
  const ctx = canvas.getContext('2d');
  const view = Object.create(m);
  view.ctx = ctx;
  view.toS = (x,y) => {
    const p = street.latLngToContainerPoint([y/KY,x/KX]);
    return [p.x,p.y];
  };
  view.visible = (x,y,pad) => {
    const b = view.bounds;
    return x>=b.left-pad && x<=b.right+pad && y>=b.bottom-pad && y<=b.top+pad;
  };
  let frame, timer, loaded = false;
  function draw() {
    if(frame || host.hidden) return;
    frame = requestAnimationFrame(() => {
      frame = null;
      if (!host.clientWidth || !street.getCenter()) return;
      const {x:w,y:h} = street.getSize();
      const bounds = street.getBounds();
      view.bounds = {left:bounds.getWest()*KX,right:bounds.getEast()*KX,
        bottom:bounds.getSouth()*KY,top:bounds.getNorth()*KY};
      Object.assign(view,{w,h,k:street.options.crs.scale(street.getZoom())/(360*KX)});
      L.DomUtil.setPosition(canvas,street.containerPointToLayerPoint([0,0]));
      const d = devicePixelRatio || 1;
      canvas.width = w*d;
      canvas.height = h*d;
      canvas.style.width = w+'px';
      canvas.style.height = h+'px';
      ctx.scale(d,d);
      view.opt.layer(ctx,view);
    });
  }
  view.draw = draw;
  street.on('move resize zoom',draw);
  street.on('mousemove click',e => {
    const km = [e.latlng.lng*KX,e.latlng.lat*KY];
    if(e.type==='click') view.opt.click(view,km);
    else view.opt.hover(view,km,e.originalEvent);
  });
  street.on('mouseout movestart',hideTip);
  new ResizeObserver(()=>{
    if(host.clientWidth) street.invalidateSize({animate:false});
  }).observe(host);

  function home() {
    street.fitBounds([[18.8,-9],[37.6,12.5]],{padding:[20,20],animate:false});
    m.atHome = true;
  }
  function go(lng,lat,k) {
    m.atHome = false;
    street.setView([lat,lng],Math.log2(k*360*KX/256),{animate:false});
  }
  function toggle(active) {
    clearTimeout(timer);
    hideTip();
    if(!active && street.getZoom() !== undefined) {
      const center = street.getCenter();
      m.cx = center.lng*KX;
      m.cy = center.lat*KY;
      m.k = Math.min(60,street.options.crs.scale(street.getZoom())/(360*KX));
    }
    host.hidden = !active;
    m.el.hidden = active;
    button.textContent = active ? 'Local map' : 'OpenStreetMap';
    status.textContent = '';
    if(active) {
      Object.assign(m,{draw,home,flyTo:go});
      street.invalidateSize({animate:false});
      if(m.atHome || !m.w) home();
      else go(m.cx/KX,m.cy/KY,m.k);
      loaded = false;
      timer = setTimeout(fallback,12000);
      tiles.addTo(street);
      draw();
    } else {
      tiles.remove();
      Object.assign(m,local);
      if(m.atHome) m.home();
      else m.draw();
    }
  }
  function fallback() {
    if(loaded || host.hidden) return;
    toggle(false);
    status.textContent = 'Street tiles unavailable. Showing the local map.';
  }
  tiles.on('tileload',()=>{loaded=true;clearTimeout(timer)});
  tiles.on('load',()=>queueMicrotask(fallback));
  street.on('dragstart',()=>{m.atHome=false});
  street.on('zoomstart',()=>{m.atHome=false});
  button.onclick = () => toggle(host.hidden);
  toggle(true);
}
