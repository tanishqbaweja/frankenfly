// GR (2026-11-04): contact-hardening soft shadows (PCSS) for the close renders.
// three.js 0.170's PCF branch of getShadow() is replaced, before any material compiles, by a percentage-closer soft
// shadow: a blocker search, then a Vogel-disk PCF whose radius grows with the blocker-to-receiver distance, the way a
// light source of finite size makes them. A leg tip touching the ground casts a crisp shadow; the body 1 mm up casts a
// soft one. Use with renderer.shadowMap.type = PCFShadowMap. The light's shadow.radius carries one number per frame:
// k = penumbra width in shadow-map uv per unit of shadow depth = 2 tan(angular radius) x (far - near) / frustum width,
// so the result does not depend on how far the frustum is zoomed (pcssK() below).
// The disk is rotated per receiver point by a hash of its light-space position (stable as the camera moves: no
// screen-space crawl). Deterministic: no time input.
import * as THREE from 'three';

let patched = false;

export function patchPCSS({ blocker = 20, pcf = 64, search = 0.07, minTexels = 1.2, maxUV = 0.03 } = {}) {
  if (patched) return;
  patched = true;
  const src = THREE.ShaderChunk.shadowmap_pars_fragment;
  const a = src.indexOf('#if defined( SHADOWMAP_TYPE_PCF )');
  const b = src.indexOf('#elif defined( SHADOWMAP_TYPE_PCF_SOFT )');
  if (a < 0 || b < 0) throw new Error('pcss: unexpected shadowmap_pars_fragment');
  const body = /* glsl */`#if defined( SHADOWMAP_TYPE_PCF )
			// PCSS (GR pass): shadowRadius = k (penumbra uv per unit of shadow depth)
			float kPen = shadowRadius;
			vec2 texelSize = vec2( 1.0 ) / shadowMapSize;
			vec2 uv0 = shadowCoord.xy;
			float zR = shadowCoord.z;
			float rot = 6.2831853 * fract( 52.9829189 * fract( dot( floor( uv0 * shadowMapSize * 0.5 ), vec2( 0.06711056, 0.00583715 ) ) ) );
			float cr = cos( rot ), sr = sin( rot );
			float searchR = max( ${search.toFixed(4)} * kPen, 3.0 * texelSize.x );
			float sumB = 0.0, nB = 0.0;
			for ( int i = 0; i < ${blocker}; i ++ ) {
				float fi = float( i ) + 0.5;
				float r = sqrt( fi / ${blocker}.0 );
				float th = fi * 2.3999632;
				vec2 d = vec2( cos( th ), sin( th ) ) * r;
				d = vec2( d.x * cr - d.y * sr, d.x * sr + d.y * cr );
				float z = unpackRGBAToDepth( texture2D( shadowMap, uv0 + d * searchR ) );
				if ( z < zR ) { sumB += z; nB += 1.0; }
			}
			if ( nB < 0.5 ) {
				shadow = 1.0;
			} else {
				float zB = sumB / nB;
				float pen = clamp( ( zR - zB ) * kPen, ${minTexels.toFixed(2)} * texelSize.x, ${maxUV.toFixed(4)} );
				float s = 0.0;
				for ( int i = 0; i < ${pcf}; i ++ ) {
					float fi = float( i ) + 0.5;
					float r = sqrt( fi / ${pcf}.0 );
					float th = fi * 2.3999632;
					vec2 d = vec2( cos( th ), sin( th ) ) * r;
					d = vec2( d.x * cr - d.y * sr, d.x * sr + d.y * cr );
					s += texture2DCompare( shadowMap, uv0 + d * pen, zR );
				}
				shadow = s / ${pcf}.0;
			}
		`;
  THREE.ShaderChunk.shadowmap_pars_fragment = src.slice(0, a) + body + src.slice(b);
}

// k for a directional light whose shadow camera spans `width` mm (right - left) and near..far; angular radius in deg
export function pcssK(angDeg, width, near, far) {
  return (2 * Math.tan((angDeg * Math.PI) / 180) * (far - near)) / Math.max(1e-6, width);
}
