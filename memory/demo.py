import os
import random
import pandas as pd
from datetime import datetime, timedelta
from langchain.memory import ConversationSummaryMemory
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.graphs import Neo4jGraph
from openai import OpenAI
from langchain_core.runnables import Runnable
from langchain_core.outputs import Generation
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from pydantic import Field
from typing import Dict, Any, List


# 阿里云百炼API配置
client = OpenAI(
    api_key="sk-27855c46a8f24e39bd983f1fc5730ed6",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 统一设备配置（GPU）
FAISS_DEVICE = "cuda"


class Qwen25MedAPI(BaseLanguageModel, Runnable):
    model_name: str = Field(default="qwen-plus")
    client: OpenAI = Field(default=None)  # 设置默认值为None
    
    class Config:
        arbitrary_types_allowed = True  # 允许OpenAI类型的字段
    
    def __init__(self, model_name: str = "qwen-plus"):
        # 调用父类初始化方法时显式传递参数
        super().__init__(model_name=model_name)
        self.client = OpenAI(
            api_key="sk-27855c46a8f24e39bd983f1fc5730ed6",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        print(f"初始化Qwen2.5-Med模型API调用（{model_name}）...")


    # 实现BaseLanguageModel要求的抽象方法
    def generate_prompt(self, prompts, stop=None, callbacks=None, **kwargs):
        # 简化实现，实际项目可能需要更完善的处理
        results = []
        for prompt in prompts:
            text = prompt.to_string()
            response = self.generate(text)
            results.append(Generation(text=response.text))
        return LLMResult(generations=[results])
    
    def agenerate_prompt(self, prompts, stop=None, callbacks=None,** kwargs):
        # 异步实现，这里简化处理
        return self.generate_prompt(prompts, stop, callbacks, **kwargs)
    
    def predict(self, text: str) -> str:
        response = self.generate(text)
        return response.text
    
    async def apredict(self, text: str) -> str:
        return self.predict(text)
    
    def predict_messages(self, messages,** kwargs):
        prompt = "\n".join([f"{m.role}: {m.content}" for m in messages])
        return self.generate(prompt)
    
    async def apredict_messages(self, messages, **kwargs):
        return self.predict_messages(messages,** kwargs)
    
    def invoke(self, input, config=None, **kwargs):
        if isinstance(input, dict):
            prompt = input.get("prompt", "")
        else:
            prompt = str(input)
        return self.generate(prompt)
    
    def generate(self, prompt, max_tokens=2000):
        print("\nQwen2.5-Med正在分析并生成回答...")
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "你是一名专业的肿瘤科医生，根据提供的患者信息给出专业医学建议。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=0.7
            )
            answer = response.choices[0].message.content
            return Generation(text=answer)
        except Exception as e:
            print(f"API调用出错: {str(e)}")
            return Generation(text=f"抱歉，处理请求时发生错误: {str(e)}")


    # 实现必要的属性和方法
    @property
    def _llm_type(self) -> str:
        return "qwen25-med"
    
    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model_name": self.model_name}


# 个体记忆类 - 基于Faiss管理单个患者的记忆
class PatientMemory:
    def __init__(self, patient_id, llm):
        self.patient_id = patient_id
        self.embeddings = SentenceTransformerEmbeddings(
            model_name="bge-base-zh-v1.5",
            model_kwargs={"device": FAISS_DEVICE},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # 初始化患者专属的Faiss数据库（使用患者ID作为文件名）
        self.db_path = f"patient_{patient_id}_memory"
        if os.path.exists(self.db_path):
            self.vector_db = FAISS.load_local(
                self.db_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print(f"已加载患者 {patient_id} 的现有记忆数据库")
        else:
            self.vector_db = FAISS.from_texts([f"患者ID: {patient_id} - 初始记录"], self.embeddings)
            self.vector_db.save_local(self.db_path)
            print(f"已创建患者 {patient_id} 的新记忆数据库")
        
        # 保留对话摘要记忆
        self.conv_memory = ConversationSummaryMemory(
            llm=llm,
            memory_key=f"patient_{patient_id}_memory",
            return_messages=True
        )
        self.clinical_data = []  # 仍保留原始数据列表用于快速访问

    def add_clinical_data(self, data, data_type="随访记录"):
        """添加临床数据到个体记忆（同时更新Faiss数据库）"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_data = f"[{timestamp}] {data_type}: {data}"
        
        # 存储原始数据
        self.clinical_data.append({
            "timestamp": timestamp,
            "type": data_type,
            "content": data
        })
        
        # 更新向量数据库并持久化
        self.vector_db.add_texts([formatted_data])
        self.vector_db.save_local(self.db_path)
        
        # 更新对话摘要
        self.conv_memory.save_context(
            {"input": f"添加{data_type}"},
            {"output": f"已记录{data_type}，关键信息：{data[:100]}..."}
        )
        
        print(f"已为患者 {self.patient_id} 添加 {data_type} 并更新Faiss数据库")

    def retrieve_relevant(self, query, k=3):
        """检索相关的个体记忆"""
        return self.vector_db.similarity_search(query, k=k)

    def get_summary(self):
        """获取患者记忆摘要"""
        return self.conv_memory.load_memory_variables({})

    def clear_memory(self):
        """清除患者记忆（用于测试或数据重置）"""
        if os.path.exists(self.db_path):
            import shutil
            shutil.rmtree(self.db_path)
        self.vector_db = FAISS.from_texts([f"患者ID: {self.patient_id} - 记忆已重置"], self.embeddings)
        self.vector_db.save_local(self.db_path)
        self.clinical_data = []
        print(f"已清除患者 {self.patient_id} 的所有记忆数据")


# 图管理类 - 仅管理Neo4j知识图谱
class GraphManager:
    def __init__(self, neo4j_url, neo4j_user, neo4j_password):
        # 连接知识图谱
        self.neo4j_graph = Neo4jGraph(
            url=neo4j_url,
            username=neo4j_user,
            password=neo4j_password
        )
        print("已连接到Neo4j知识图谱")
        
        # 初始化知识图谱模式（如不存在）
        self._initialize_kg_schema()
    
    def _initialize_kg_schema(self):
        """初始化知识图谱的基本模式"""
        # 创建约束确保唯一性
        self.neo4j_graph.query("""
        CREATE CONSTRAINT IF NOT EXISTS FOR (p:Patient) REQUIRE p.id IS UNIQUE
        """)
        self.neo4j_graph.query("""
        CREATE CONSTRAINT IF NOT EXISTS FOR (d:Diagnosis) REQUIRE d.name IS UNIQUE
        """)
        self.neo4j_graph.query("""
        CREATE CONSTRAINT IF NOT EXISTS FOR (t:Treatment) REQUIRE t.name IS UNIQUE
        """)
        self.neo4j_graph.query("""
        CREATE CONSTRAINT IF NOT EXISTS FOR (s:Symptom) REQUIRE s.name IS UNIQUE
        """)


    def add_to_kg(self, patient_id, diagnosis, symptoms, treatment):
        """将患者信息添加到知识图谱，避免重复创建节点"""

        # 确保患者节点唯一
        self.neo4j_graph.query("""
            MERGE (p:Patient {id: $patient_id})
        """, params={"patient_id": patient_id})

        # 确保诊断节点唯一，并与患者建立关系
        self.neo4j_graph.query("""
            MERGE (d:Diagnosis {name: $diagnosis})
            MERGE (p:Patient {id: $patient_id})
            MERGE (p)-[:HAS_DIAGNOSIS]->(d)
        """, params={"diagnosis": diagnosis, "patient_id": patient_id})

        # 确保症状节点唯一，并建立关系
        for symptom in symptoms:
            self.neo4j_graph.query("""
                MERGE (s:Symptom {name: $symptom})
                MERGE (p:Patient {id: $patient_id})
                MERGE (d:Diagnosis {name: $diagnosis})
                MERGE (p)-[:EXPERIENCES]->(s)
                MERGE (s)-[:ASSOCIATED_WITH]->(d)
            """, params={
                "symptom": symptom,
                "patient_id": patient_id,
                "diagnosis": diagnosis
            })

        # 确保治疗节点唯一，并建立关系
        self.neo4j_graph.query("""
            MERGE (t:Treatment {name: $treatment})
            MERGE (p:Patient {id: $patient_id})
            MERGE (d:Diagnosis {name: $diagnosis})
            MERGE (p)-[:RECEIVES]->(t)
            MERGE (t)-[:USED_FOR]->(d)
        """, params={
            "treatment": treatment,
            "patient_id": patient_id,
            "diagnosis": diagnosis
        })

        print(f"已将患者 {patient_id} 的信息添加到知识图谱（无重复）")

    def get_treatment_options(self, diagnosis):
        """从知识图谱获取特定诊断的治疗方案"""
        result = self.neo4j_graph.query(f"""
        MATCH (d:Diagnosis {{name: '{diagnosis}'}})<-[:USED_FOR]-(t:Treatment)
        RETURN t.name AS treatment, COUNT(DISTINCT (t)<-[:RECEIVES]-(p:Patient)) AS patient_count
        ORDER BY patient_count DESC
        LIMIT 5
        """)
        return result


# 记忆控制器 - 协调个体记忆与知识图谱
class MemoryController:
    def __init__(self, neo4j_url, neo4j_user, neo4j_password, llm):
        self.patient_memories = {}  # 存储活跃患者的记忆
        self.graph_manager = GraphManager(neo4j_url, neo4j_user, neo4j_password)
        self.llm = llm
    
    def get_patient_memory(self, patient_id):
        """获取或创建患者记忆"""
        if patient_id not in self.patient_memories:
            self.patient_memories[patient_id] = PatientMemory(patient_id, self.llm)
            print(f"已创建新患者 {patient_id} 的记忆")
        return self.patient_memories[patient_id]
    
    def add_patient_case(self, patient_id, diagnosis, symptoms, treatment, initial_notes):
        """添加新患者病例"""
        # 检查患者是否已存在
        if patient_id in self.patient_memories:
            print(f"患者 {patient_id} 已存在，不会重复添加")
            return
            
        # 获取患者记忆
        patient_memory = self.get_patient_memory(patient_id)
        
        # 添加初始临床数据
        patient_memory.add_clinical_data(initial_notes, "初始病历")
        patient_memory.add_clinical_data(diagnosis, "诊断结果")
        patient_memory.add_clinical_data(treatment, "治疗方案")
        
        # 添加到知识图谱
        self.graph_manager.add_to_kg(patient_id, diagnosis, symptoms, treatment)
    
    def add_follow_up(self, patient_id, follow_up_notes):
        """添加随访记录"""
        patient_memory = self.get_patient_memory(patient_id)
        patient_memory.add_clinical_data(follow_up_notes, "随访记录")
        
        # 提取关键信息更新知识图谱（简化版）
        self.graph_manager.neo4j_graph.query(f"""
        MATCH (p:Patient {{id: '{patient_id}'}})
        MERGE (f:FollowUp {{date: '{datetime.now().strftime("%Y-%m-%d")}'}})
        SET f.notes = '{follow_up_notes[:500]}'
        MERGE (p)-[:HAS_FOLLOWUP]->(f)
        """)
    
    def get_relevant_information(self, patient_id, query, context_type="routine"):
        """获取相关的记忆信息"""
        patient_memory = self.get_patient_memory(patient_id)
        
        # 根据上下文类型调整检索策略（仅个体记忆）
        if context_type == "emergency":
            individual_k = 5
        elif context_type == "treatment":
            individual_k = 2
        else:  # routine
            individual_k = 3
        
        # 检索个体记忆
        individual_info = patient_memory.retrieve_relevant(query, k=individual_k)
        
        # 从知识图谱获取治疗方案
        diagnosis = next((item for item in individual_info if "诊断结果" in item.page_content), None)
        if diagnosis:
            diagnosis_text = diagnosis.page_content.split("诊断结果:")[1].strip()
            treatment_options = self.graph_manager.get_treatment_options(diagnosis_text)
        else:
            treatment_options = []
        
        return {
            "individual": individual_info,
            "treatment_options": treatment_options
        }


# 病情变化模拟器
class ConditionSimulator:
    def __init__(self, base_condition):
        self.base_condition = base_condition  # 基础病情
        self.current_state = "stable"  # 初始状态：稳定
        self.progress_days = 0  # 病程天数
        self.possible_complications = self._get_possible_complications()

    def _get_possible_complications(self):
        """根据基础病情生成可能的并发症"""
        if "肺腺癌" in self.base_condition:
            return {
                "骨痛加剧": 0.3,
                "咳嗽加重": 0.4,
                "呼吸困难": 0.25,
                "发热感染": 0.15,
                "恶心呕吐": 0.35
            }
        return {}

    def simulate_days_passing(self, days=1):
        """模拟天数流逝对病情的影响"""
        self.progress_days += days
        
        # 随时间增加病情变化概率
        change_probability = min(0.1 * (self.progress_days // 7), 0.8)
        
        if random.random() < change_probability:
            # 随机选择一种状态变化
            self.current_state = random.choice(["improving", "worsening", "stable"])
            
            if self.current_state == "worsening":
                # 出现并发症
                complications = []
                for comp, prob in self.possible_complications.items():
                    if random.random() < prob:
                        complications.append(comp)
                return {"state": "worsening", "complications": complications}
                
            elif self.current_state == "improving":
                return {"state": "improving", "symptoms": ["症状减轻", "体力改善"]}
        
        return {"state": "stable", "message": "病情保持稳定"}


# 肿瘤智能体主类
class OncologyAgent:
    def __init__(self, memory_controller, llm):
        self.memory_controller = memory_controller
        self.llm = llm
        self.prompt_template = PromptTemplate(
            input_variables=["patient_info", "treatment_options", "query"],
            template="""
            作为一名肿瘤专科医生，请根据以下信息回答关于患者的问题：
            
            患者信息：
            {patient_info}
            
            可能的治疗方案：
            {treatment_options}
            
            问题：{query}
            
            请提供专业、循证的医学建议，基于患者的具体情况与知识图谱参考。
            """
        )
        self.chain = LLMChain(llm=llm, prompt=self.prompt_template)
    
    def process_query(self, patient_id, query, context_type="routine"):
        """处理患者查询并生成回答"""
        # 获取相关记忆信息
        relevant_info = self.memory_controller.get_relevant_information(
            patient_id, query, context_type
        )
        
        # 格式化信息
        patient_info = "\n".join([doc.page_content for doc in relevant_info["individual"]])
        
        treatment_options = ""
        if relevant_info["treatment_options"]:
            treatment_options = "\n".join([
                f"- {item['treatment']} (使用过的患者数: {item['patient_count']})" 
                for item in relevant_info["treatment_options"]
            ])
        
        # 生成回答
        response = self.chain.run(
            patient_info=patient_info,
            treatment_options=treatment_options,
            query=query
        )
        
        # 更新对话记忆
        patient_memory = self.memory_controller.get_patient_memory(patient_id)
        patient_memory.conv_memory.save_context(
            {"input": query},
            {"output": response[:100]}  # 仅保存部分摘要以节省空间
        )
        
        return response


# 扩展OncologyAgent类以支持对话流程
class InteractiveOncologyAgent(OncologyAgent):
    def __init__(self, memory_controller, llm, patient_id):
        super().__init__(memory_controller, llm)
        self.patient_id = patient_id
        self.condition_simulator = ConditionSimulator(
            self._get_patient_diagnosis()
        )
        self.conversation_history = []

    def _get_patient_diagnosis(self):
        """获取患者诊断信息"""
        patient_memory = self.memory_controller.get_patient_memory(self.patient_id)
        for item in patient_memory.clinical_data:
            if item["type"] == "诊断结果":
                return item["content"]
        return ""

    def simulate_follow_up_visit(self, days_since_last_visit=7):
        """模拟随访就诊对话"""
        print(f"\n===== 模拟随访（距上次就诊{days_since_last_visit}天） =====")
        
        # 模拟病情变化
        condition_change = self.condition_simulator.simulate_days_passing(days_since_last_visit)
        
        # 生成患者主诉
        patient_complaint = self._generate_patient_complaint(condition_change)
        print(f"患者主诉: {patient_complaint}")
        
        # 医生询问
        doctor_question = self._generate_doctor_question(patient_complaint)
        print(f"医生: {doctor_question}")
        
        # 患者回答
        patient_response = self._generate_patient_response(condition_change)
        print(f"患者: {patient_response}")
        
        # 医生给出建议
        full_query = f"{patient_complaint}。{patient_response}"
        doctor_advice = self.process_query(self.patient_id, full_query, "followup")
        print(f"医生建议: {doctor_advice}")
        
        # 记录随访
        self.memory_controller.add_follow_up(
            self.patient_id, 
            f"随访：{patient_complaint}。医生建议：{doctor_advice[:100]}"
        )
        
        # 保存对话历史
        self.conversation_history.append({
            "date": datetime.now().strftime("%Y-%m-%d"),
            "patient_complaint": patient_complaint,
            "doctor_advice": doctor_advice
        })
        
        return doctor_advice

    def _generate_patient_complaint(self, condition_change):
        """生成患者主诉"""
        if condition_change["state"] == "worsening":
            if condition_change["complications"]:
                return f"医生，我最近{','.join(condition_change['complications'])}，感觉不太好，已经持续几天了"
            return "医生，我感觉病情好像加重了，很不舒服"
        elif condition_change["state"] == "improving":
            return "医生，我感觉好多了，症状减轻了不少，恢复得不错"
        else:
            return "医生，我来复查一下，情况基本稳定，没什么特别的变化"


    def _generate_doctor_question(self, complaint):
        """根据患者主诉生成更具针对性的医生询问"""
        if "加重" in complaint or "不太好" in complaint:
            # 针对病情恶化的情况，询问症状持续时间和缓解措施
            return "这些不适症状持续多久了？有没有尝试过什么缓解方法？"
        elif "减轻" in complaint or "好多了" in complaint:
            # 针对病情好转的情况，询问用药和恢复细节
            return "目前的用药方案有没有按时执行？症状减轻的具体表现是什么？"
        else:  # 病情稳定时
            # 针对稳定情况，询问生活状态和潜在变化
            return "最近的体力状态和食欲相比上次有变化吗？有没有出现新的不适？"


    def _generate_patient_response(self, condition_change):
        """生成患者回答（与医生问题对应）"""
        if condition_change["state"] == "worsening":
            # 回应医生关于持续时间和缓解措施的问题
            return "这些症状大概有3天了，晚上睡不着，吃不下东西，还没尝试过特殊缓解方法"
        elif condition_change["state"] == "improving":
            # 回应医生关于用药和症状变化的问题
            return "一直按时用药，咳嗽和疼痛减轻了很多，现在能正常走路和吃饭了"
        else:
            # 回应医生关于体力和食欲的问题
            return "体力和食欲跟上次差不多，睡眠也还行，没有出现新的不适症状"



# 演示程序
def demo():
    # 初始化组件
    print("===== 初始化肿瘤患者管理智能体 =====")
    llm = Qwen25MedAPI(model_name="qwen-plus")  # 使用API调用的Qwen模型
    
    # 连接Neo4j（请替换为您的实际Neo4j连接信息）
    neo4j_url = "bolt://localhost:7687"
    neo4j_user = "neo4j"
    neo4j_password = "Ee818313"  # 默认密码，实际使用时应修改
    
    # 创建记忆控制器
    memory_controller = MemoryController(neo4j_url, neo4j_user, neo4j_password, llm)
    
    # 创建肿瘤智能体
    agent = OncologyAgent(memory_controller, llm)
    
    # 添加示例患者
    print("\n===== 添加示例患者 =====")
    patient_id = "P12345"
    diagnosis = "肺腺癌 (IV期)"
    symptoms = ["咳嗽", "胸痛", "呼吸困难", "体重下降"]
    treatment = "培美曲塞联合顺铂化疗，每3周一次"
    initial_notes = "患者男性，65岁，有30年吸烟史，确诊肺腺癌IV期，伴随骨转移。PS评分2分，肝肾功能正常。"
    
    # memory_controller.add_patient_case(patient_id, diagnosis, symptoms, treatment, initial_notes)
    
    # # 添加随访记录
    # print("\n===== 添加随访记录 =====")
    # follow_up_1 = "第一次化疗后1周随访：患者报告轻度恶心和疲劳，无发热。血常规显示白细胞计数3.2×10^9/L，血小板正常。"
    # memory_controller.add_follow_up(patient_id, follow_up_1)
    
    # follow_up_2 = "第二次化疗后2周随访：咳嗽和胸痛症状减轻，呼吸困难改善。CT显示肺部病灶缩小约20%。计划继续原方案化疗。"
    # memory_controller.add_follow_up(patient_id, follow_up_2)
    
    # 处理查询
    print("\n===== 处理患者查询 =====")
    query = "患者目前治疗效果如何？是否需要调整治疗方案？"
    print(f"查询: {query}")
    
    response = agent.process_query(patient_id, query, context_type="treatment")
    print("\n智能体回答:")
    print(response)
    
    # 另一个查询
    print("\n===== 第二个查询 =====")
    query = "患者出现新的骨痛症状，应该如何处理？"
    print(f"查询: {query}")
    
    response = agent.process_query(patient_id, query, context_type="emergency")
    print("\n智能体回答:")
    print(response)
    
    # 模拟医患对话流程
    print("\n===== 模拟医患对话流程 =====")
    interactive_agent = InteractiveOncologyAgent(memory_controller, llm, patient_id)
    
    # 第一次随访（2周后）
    interactive_agent.simulate_follow_up_visit(14)
    
    # 第二次随访（3周后）
    interactive_agent.simulate_follow_up_visit(21)
    
    # 第三次随访（4周后）
    interactive_agent.simulate_follow_up_visit(28)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
    demo()
