**YOLO+DeepSeek大模型安全帽智能检测系统**
YOLO+DeepSeek+Pytorch+SpringBoot+Flask+Vue
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a1712d115cf54c37b32581cd502c2c73.png)

可使用YOLOV11进行目标检测，检测图片、视频、摄像头三种方式，检测完成后并使用DeepSeek、Qwen等大模型对检测结果给出相关建议，并可将检测报告导出为PDF文件。另外添加可视化界面对检测结果进行可视化显示。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d5c3db91f36a4178bcb9aef846ac972d.png)

使用YOLO、DeepSeek、Qwen、Pytorch、SpringBoot、MyBatis-Plus、Vue3、Echarts、Ts、element-plus、Flask、Axios、MySQL等技术。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c1b1e3181156477abc72203cb39b3de6.png)

：
1.整理好的yolo格式的数据集
2.详细的系统部署教程
3.实时视频，摄像头，图片检测
4.代码简洁，有注释
5.提供训练好的yolo权重
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5c2eb81a36fc4db0ae02af60c02aab75.png)



注意:
可定制其他检测车辆，树木，火焰，人员，安全帽，烟雾，情绪，口罩佩戴……等各种物体都可以定制

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c1685f5feeb344fc867218e50f404ccc.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cd42d8e56bd246d880453952b7239b69.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/45f073b33b004122b4ecb5b6b8634f35.png)
**“基于YOLO+DeepSeek的安全帽智能检测系统”**。
这套方案采用 **前后端分离** 架构：
*   **前端**: Vue 3 + Element Plus + ECharts (可视化大屏、检测界面)
*   **后端业务**: Java SpringBoot (用户管理、记录存储、PDF导出、调用AI)
*   **后端算法**: Python Flask (YOLO推理、视频流处理)
*   **大模型**: DeepSeek/Qwen API (生成安全建议)

---

### 📊 1. 系统功能模块概览表

| 模块名称 | 功能描述 | 关键技术 | 对应截图 |
| :--- | :--- | :--- | :--- |
| **用户认证** | 登录/注册/权限管理 | Spring Security, JWT | 图1 (登录页) |
| **数据可视化** | 统计图表 (柱状/饼图/雷达图) | ECharts, MySQL统计 | 图2 (首页大屏) |
| **单图检测** | 上传图片，YOLO识别，AI分析 | Vue Upload, YOLO, DeepSeek | 图3 (AI分析) |
| **批量检测** | 文件夹上传，列表展示，结果对比 | Multi-part Upload, Table | 图4 (批量列表) |
| **视频/摄像头** | 实时流检测，FPS显示 | OpenCV, WebSocket/MJPEG | (需求描述) |
| **报告导出** | 生成包含图片和分析的PDF | iTextPDF / JasperReports | (需求描述) |

---

### 🛠️ 2. 核心代码实现

#### A. 数据库设计 (MySQL)

```sql
-- 检测记录表
CREATE TABLE detection_records (
    id BIGINT PRIMARY KEY AUTO_INCREMENT,
    user_id BIGINT,
    file_path VARCHAR(255),
    result_type VARCHAR(50), -- 'Helmet' or 'noHelmet'
    confidence DECIMAL(5,4),
    ai_analysis TEXT,        -- DeepSeek生成的建议
    detect_time DATETIME DEFAULT CURRENT_TIMESTAMP,
    cost_time_ms INT
);

-- 统计表 (用于首页ECharts)
-- 实际项目中通常通过 SQL GROUP BY 实时查询，此处省略
```

#### B. 算法服务层 (Python Flask + YOLO)

这是系统的核心，负责加载模型并推理。

**`app.py` (Python)**
```python
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import time
import os

app = Flask(__name__)
CORS(app)

# 加载训练好的安全帽模型 (假设标签: 0:Helmet, 1:noHelmet)
model = YOLO('weights/helmet_best.pt') 

@app.route('/api/detect/image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    
    start = time.time()
    results = model.predict(source=img, conf=0.5, verbose=False)
    end = time.time()
    
    detections = []
    annotated_img = img.copy()
    
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            label = model.names[cls_id]
            
            # 绘制框
            x1, y1, x2, y2 = map(int, xyxy)
            color = (0, 255, 0) if label == 'Helmet' else (0, 0, 255)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_img, f'{label} {conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            detections.append({
                "class": label,
                "confidence": round(conf, 4),
                "box": [int(x) for x in xyxy]
            })
    
    # 转Base64返回给前端
    _, buffer = cv2.imencode('.jpg', annotated_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "code": 200,
        "data": {
            "image": f"data:image/jpeg;base64,{img_base64}",
            "detections": detections,
            "time_cost": round(end - start, 4)
        }
    })

@app.route('/api/video_stream')
def video_stream():
    """摄像头/视频流推流接口"""
    cap = cv2.VideoCapture(0) # 0为摄像头，或传入视频路径
    
    def generate():
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            results = model.predict(source=frame, conf=0.5, verbose=False)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = model.names[int(box.cls[0])]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, cls, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

#### C. 业务后端 (Java SpringBoot)

负责调用Python服务，并集成DeepSeek生成建议。

**`DetectionController.java`**
```java
@RestController
@RequestMapping("/api/detection")
@CrossOrigin(origins = "*")
public class DetectionController {

    @Autowired
    private DetectionService detectionService;
    
    @Autowired
    private DeepSeekService deepSeekService; // 封装了DeepSeek API调用

    @PostMapping("/upload")
    public Result<?> uploadAndDetect(@RequestParam("file") MultipartFile file) {
        try {
            // 1. 调用Python服务进行YOLO检测
            Map<String, Object> yoloResult = detectionService.callPythonAI(file);
            
            // 2. 提取检测结果文本 (例如: "检测到3个Helmet, 1个noHelmet")
            String summary = buildSummary((List<Map>) yoloResult.get("detections"));
            
            // 3. 调用DeepSeek生成安全建议
            String prompt = "在建筑工地场景中，" + summary + "。请作为安全专家，给出简短的安全整改建议。";
            String aiAdvice = deepSeekService.chat(prompt);
            
            // 4. 组装返回
            yoloResult.put("ai_advice", aiAdvice);
            
            // 5. 保存记录到MySQL (省略)
            
            return Result.success(yoloResult);
        } catch (Exception e) {
            return Result.error("检测失败");
        }
    }
}
```

#### D. 前端实现 (Vue 3 + ECharts)

**`Dashboard.vue` (首页可视化)**
```html
<template>
  <div class="dashboard">
    <!-- 顶部统计卡片 -->
    <el-row :gutter="20">
      <el-col :span="8">
        <el-card>
          <h3>不同种类检测个数</h3>
          <div ref="chartBar" style="height: 300px;"></div>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card>
          <h3>不同用户预测个数</h3>
          <div ref="chartPie" style="height: 300px;"></div>
        </el-card>
      </el-col>
      <el-col :span="8">
        <el-card>
          <h3>平均置信度</h3>
          <div ref="chartRadar" style="height: 300px;"></div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue';
import * as echarts from 'echarts';

const chartBar = ref(null);
const chartPie = ref(null);
const chartRadar = ref(null);

onMounted(() => {
  // 初始化柱状图 ( Helmet vs noHelmet )
  const barChart = echarts.init(chartBar.value);
  barChart.setOption({
    xAxis: { type: 'category', data: ['Helmet', 'noHelmet'] },
    yAxis: { type: 'value' },
    series: [{ data: [280, 150], type: 'bar', itemStyle: { color: '#67C23A' } }]
  });

  // 初始化饼图 (用户分布)
  const pieChart = echarts.init(chartPie.value);
  pieChart.setOption({
    series: [{
      type: 'pie',
      radius: '50%',
      data: [
        { value: 1208, name: 'admin' },
        { value: 333, name: 'user1' },
        { value: 222, name: 'user2' }
      ]
    }]
  });
  
  // 雷达图同理...
});
</script>
```

**`ImageDetect.vue` (检测与AI分析)**
```html
<template>
  <div class="detect-page">
    <el-upload action="#" :http-request="handleUpload" :show-file-list="false">
      <el-button type="primary">上传图片检测</el-button>
    </el-upload>

    <div v-if="resultImage" class="result-container">
      <img :src="resultImage" class="detected-img" />
      
      <div class="ai-panel">
        <h3>🤖 AI 安全分析报告 (DeepSeek)</h3>
        <div class="advice-text" v-html="aiAdvice"></div>
        <el-button type="success" @click="exportPDF">📄 导出PDF报告</el-button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref } from 'vue';
import axios from 'axios';

const resultImage = ref('');
const aiAdvice = ref('');

const handleUpload = async (options) => {
  const formData = new FormData();
  formData.append('file', options.file);
  
  const res = await axios.post('http://localhost:8080/api/detection/upload', formData);
  if (res.data.code === 200) {
    resultImage.value = res.data.data.image; // 后端返回的Base64图
    aiAdvice.value = res.data.data.ai_advice.replace(/\n/g, '<br>'); // 格式化文本
  }
};

const exportPDF = () => {
  // 调用后端 /api/export/pdf 接口
  alert("正在生成PDF...");
};
</script>

<style scoped>
.result-container { display: flex; gap: 20px; margin-top: 20px; }
.detected-img { max-width: 600px; border: 1px solid #ddd; }
.ai-panel { flex: 1; background: #f5f7fa; padding: 20px; border-radius: 8px; }
.advice-text { line-height: 1.6; color: #333; margin-bottom: 20px; }
</style>
```

---

### 🚀 3. 如何运行与定制

1.  **准备模型**:
    *   收集安全帽数据集（标注 `Helmet`, `noHelmet`）。
    *   使用 `yolo train model=yolov8n.pt data=data.yaml epochs=100` 训练。
    *   将生成的 `best.pt` 放入 Python 项目的 `weights/` 目录。

2.  **启动服务**:
    *   **Python**: `python app.py` (端口 5000)
    *   **Java**: 运行 SpringBoot 主类 (端口 8080)
    *   **Vue**: `npm run dev` (端口 5173)

3.  **定制其他物体**:
    *   只需更换 **数据集** 和 **模型权重文件**。
    *   修改代码中的 `class_names` 映射（例如将 `Helmet` 改为 `Fire` 或 `Mask`）。
    *   系统架构无需改动，即可支持火焰、烟雾、车辆、口罩等检测。


