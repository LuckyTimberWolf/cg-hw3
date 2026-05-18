"""
OpenGL Shaders for rendering 3D Meshes in ModernGL.
"""

SCENE_VERTEX_SHADER = """
#version 330 core

// Uniforms（從 Python 傳進來的矩陣）
// u_model：物體自己的擺放位置/旋轉/縮放（物體座標 → 世界座標）
// u_view ：相機的位置和朝向（世界座標 → 相機座標）
// u_proj ：透視投影，把 3D 壓成 2D（相機座標 → 螢幕座標）
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

// 每個頂點的輸入資料（從 VBO 讀進來）
in vec3 in_position; // 頂點在「物體本身」的 3D 座標
in vec3 in_normal;   // 頂點的法向量（垂直於表面，用來算光照）
in vec2 in_uv;       // 貼圖座標（決定這個頂點對應到貼圖的哪個像素）

// 傳給 Fragment Shader 的輸出
out vec3 v_world_pos; // 頂點在世界中的真實位置（算光照要用）
out vec3 v_normal;    // 世界座標下的法向量（算光照要用）
out vec2 v_uv;        // 貼圖座標（原封不動傳下去）

void main() {
    // Step 1：把頂點從「物體座標」轉換到「世界座標」
    // vec4(in_position, 1.0) 是把 3D 座標包成 4D（齊次座標，矩陣乘法需要）
    vec4 world_pos = u_model * vec4(in_position, 1.0);

    // Step 2：把世界座標的位置存起來，之後 Fragment Shader 計算光照會用到
    v_world_pos = world_pos.xyz;

    // Step 3：把法向量也轉換到世界座標
    // 注意：法向量不能直接乘 u_model，因為縮放會讓它變歪
    // 正確做法是乘「u_model 的反轉置矩陣」（mat3 取前3x3，去掉位移）
    // 這樣法向量在任何縮放下都還是正確地垂直於表面
    v_normal = mat3(transpose(inverse(u_model))) * in_normal;

    // Step 4：貼圖座標直接傳給 Fragment Shader，不需要做任何轉換
    v_uv = in_uv;

    // Step 5：最後把頂點轉換到螢幕座標（Proj × View × World）
    // gl_Position 是 OpenGL 內建變數，這行是 Vertex Shader 最核心的一句話
    gl_Position = u_proj * u_view * world_pos;
}
"""

SCENE_FRAGMENT_SHADER = """
#version 330 core

// Uniforms（從 Python 傳進來的場景資訊）
uniform vec3 u_light_pos;   // 光源在世界座標的位置
uniform vec3 u_cam_pos;     // 相機在世界座標的位置（算高光要用）
uniform vec3 u_color;       // 物體的基本顏色（沒有貼圖時使用）
uniform sampler2D u_texture; // 貼圖（texture）
uniform bool u_use_texture;  // 這個物體有沒有貼圖？

// 從 Vertex Shader 傳進來的插值資料 
in vec3 v_world_pos; // 這個像素在世界中的位置
in vec3 v_normal;    // 這個像素的法向量（表面朝向）
in vec2 v_uv;        // 貼圖座標

// 輸出：這個像素最終的顏色
layout(location = 0) out vec4 frag_color;

void main() {

    // Step 1：決定這個像素的「底色」
    // 如果有貼圖，從貼圖取色；否則用 Python 傳進來的純色
    vec3 base_color;
    if (u_use_texture) {
        base_color = texture(u_texture, v_uv).rgb;
    } else {
        base_color = u_color;
    }

    // Step 2：準備光照計算需要的方向向量 
    // 法向量正規化（長度變成 1）
    vec3 N = normalize(v_normal);

    // 光的方向：從「這個像素」指向「光源」
    vec3 L = normalize(u_light_pos - v_world_pos);

    // 視線方向：從「這個像素」指向「相機」
    vec3 V = normalize(u_cam_pos - v_world_pos);

    // Blinn-Phong 的 H 向量（half vector）：L 和 V 的正中間方向
    vec3 H = normalize(L + V);

    // Step 3：Ambient（環境光）
    // 漫射光
    // 0.15 環境光強度
    float ambient_strength = 0.15;
    vec3 ambient = ambient_strength * base_color;

    // Step 4：Diffuse（漫射光）
    // 光打到表面，正面最亮、側面漸暗、背面沒有
    // dot(N, L) = cos(夾角)，越正面（夾角越小）值越接近 1，越亮
    // max(..., 0.0) 確保背光面（負值）不會變成負數讓顏色變奇怪
    float diff = max(dot(N, L), 0.0);
    float diffuse_strength = 0.85;
    vec3 diffuse = diffuse_strength * diff * base_color;

    // Step 5：Specular（鏡面高光）
    // 模擬光滑表面的反光白點（金屬感）
    // dot(N, H) 越大代表觀察角度越接近反射角，高光越強
    // pow(..., 32.0) 是「光澤度」，數值越大高光越小越集中（更光滑的感覺）
    float spec = pow(max(dot(N, H), 0.0), 32.0);
    float specular_strength = 0.5;
    vec3 specular = specular_strength * spec * vec3(1.0); // 高光用白色

    // Step 6：把三種光加起來，輸出最終顏色 
    // Blinn-Phong 公式：最終色 = 環境光 + 漫射光 + 高光
    vec3 result = ambient + diffuse + specular;

    // vec4 的第四個值是 alpha（透明度），1.0 代表完全不透明
    frag_color = vec4(result, 1.0);
}
"""
