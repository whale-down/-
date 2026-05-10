"""
多 Agent 协作智能招聘助手系统
包含三个核心 Agent：
1. 简历解析 Agent - 从简历文本提取结构化信息
2. 匹配评估 Agent - 基于岗位要求多维评分，含长链推理
3. 调度 Agent - 根据面试官专业、负载和日历自动安排面试
工作流：简历 -> 解析 -> 评估 -> 调度 -> 输出面试安排
"""

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional
import openai

# ========================
# 数据模型
# ========================
@dataclass
class JobRequirement:
    """岗位需求"""
    title: str
    required_skills: list[str]
    preferred_skills: list[str]
    min_years: int
    description: str

@dataclass
class CandidateResume:
    """解析后的候选人简历"""
    name: str
    email: str
    skills: list[str]
    years_of_experience: int
    education: str
    projects: list[str]
    raw_text: str

@dataclass
class Interviewer:
    """面试官信息"""
    id: str
    name: str
    expertise: list[str]          # 专业方向
    current_load: int             # 本周已安排面试数
    max_load: int = 5             # 本周最大面试数
    calendar: dict[str, list[str]] = field(default_factory=dict)  # 日期 -> 可用时间段列表

@dataclass
class InterviewSchedule:
    """面试安排结果"""
    candidate: CandidateResume
    interviewer: Interviewer
    date: str
    time_slot: str
    match_score: float
    evaluation_detail: str

# ========================
# LLM 抽象接口（支持真实 API 和模拟）
# ========================
class LLMClient(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        pass

class RealOpenAIClient(LLMClient):
    """真实的 OpenAI API 客户端"""
    def __init__(self, model: str = "gpt-4o"):
        self.model = model
        openai.api_key = os.getenv("OPENAI_API_KEY")

    def chat(self, messages, temperature=0.2):
        resp = openai.ChatCompletion.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return resp.choices[0].message.content

class MockLLMClient(LLMClient):
    """模拟 LLM，用于无 API Key 演示"""
    def __init__(self):
        self.call_count = 0

    def chat(self, messages, temperature=0.2):
        self.call_count += 1
        # 根据不同的系统提示返回模拟的 JSON 数据
        system_msg = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if "简历解析专家" in system_msg:
            return self._mock_resume_parse(messages[-1]["content"])
        elif "匹配评估专家" in system_msg:
            return self._mock_match_eval()
        elif "面试调度专家" in system_msg:
            return self._mock_schedule()
        return "{}"

    def _mock_resume_parse(self, resume_text: str) -> str:
        # 从简历文本中简单提取名字（模拟）
        if "张三" in resume_text:
            name = "张三"
            skills = ["Python", "Java", "React", "Docker", "微服务架构"]
            years = 5
            edu = "硕士"
            projects = ["电商平台重构：将单体应用拆分为微服务，吞吐量提升3倍",
                        "内部工具链开发：为公司构建CI/CD流水线"]
        elif "李四" in resume_text:
            name = "李四"
            skills = ["Python", "机器学习", "SQL", "数据分析"]
            years = 3
            edu = "本科"
            projects = ["用户画像分析：使用RFM模型聚类，提升营销转化率20%"]
        else:
            name = "未知"
            skills = []
            years = 0
            edu = "未知"
            projects = []
        result = {
            "name": name,
            "email": f"{name.lower()}@example.com",
            "skills": skills,
            "years_of_experience": years,
            "education": edu,
            "projects": projects
        }
        return json.dumps(result, ensure_ascii=False)

    def _mock_match_eval(self) -> str:
        result = {
            "score": 85,
            "reasoning": "候选人张三具备5年全栈经验，熟练掌握Python/Java及微服务架构，与后端岗位高度匹配。其电商平台重构项目体现了长链推理能力（从单体拆分为微服务，需解决数据一致性、服务发现等复杂问题），且CI/CD工具链开发表明其对DevOps有深入理解。唯一不足是缺少Kubernetes的深度实践经验，但总体符合岗位要求。",
            "is_match": True
        }
        return json.dumps(result, ensure_ascii=False)

    def _mock_schedule(self) -> str:
        result = {
            "interviewer_id": "int001",
            "date": "2026-05-13",
            "time_slot": "14:00-15:00"
        }
        return json.dumps(result, ensure_ascii=False)

# ========================
# Agent 定义
# ========================
class BaseAgent:
    """Agent 基类"""
    def __init__(self, name: str, system_prompt: str, llm: LLMClient):
        self.name = name
        self.system_prompt = system_prompt
        self.llm = llm

    def _call_llm(self, user_message: str, temperature: float = 0.2) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message}
        ]
        return self.llm.chat(messages, temperature)

class ResumeParserAgent(BaseAgent):
    """简历解析 Agent：从原始简历文本提取结构化信息"""
    def __init__(self, llm: LLMClient):
        prompt = """你是一位资深简历解析专家。请从提供的简历文本中提取以下信息，并以严格的JSON格式返回，不要包含任何额外说明。
{
  "name": "姓名",
  "email": "邮箱",
  "skills": ["技能1", "技能2"],
  "years_of_experience": 工作年限(整数),
  "education": "最高学历",
  "projects": ["项目简述1", "项目简述2"]
}
如果某项信息无法提取，请填写空字符串或空列表。"""
        super().__init__("ResumeParser", prompt, llm)

    def parse(self, resume_text: str) -> CandidateResume:
        response = self._call_llm(resume_text)
        try:
            data = json.loads(response)
        except json.JSONDecodeError:
            # 尝试提取JSON片段
            import re
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                data = json.loads(match.group())
            else:
                raise ValueError(f"简历解析失败，LLM返回无法解析: {response[:200]}")
        return CandidateResume(
            name=data.get("name", ""),
            email=data.get("email", ""),
            skills=data.get("skills", []),
            years_of_experience=data.get("years_of_experience", 0),
            education=data.get("education", ""),
            projects=data.get("projects", []),
            raw_text=resume_text
        )

class MatchEvaluatorAgent(BaseAgent):
    """匹配评估 Agent：多维评分 + 长链推理"""
    def __init__(self, llm: LLMClient):
        prompt = """你是一位资深技术面试官和人才评估专家。你的任务是将候选人简历与岗位需求进行深度匹配。
请遵循以下长链推理步骤进行思考，最后输出JSON：
1. 分析候选人技能与岗位要求技能的显式匹配度。
2. 从候选人项目描述中推断其技术深度和解决复杂问题的能力（例如，是否涉及系统设计、性能优化、故障排查等）。
3. 综合评定年限、学历、项目经验与岗位的隐性要求。
4. 给出一个0-100的匹配分数及是否推荐面试的结论。

输出严格JSON：
{
  "score": 85,
  "reasoning": "详细的推理过程...",
  "is_match": true
}"""
        super().__init__("MatchEvaluator", prompt, llm)

    def evaluate(self, candidate: CandidateResume, job: JobRequirement) -> dict:
        user_msg = f"""岗位需求：
技能要求：{job.required_skills}
优先技能：{job.preferred_skills}
最低年限：{job.min_years}
描述：{job.description}

候选人简历：
姓名：{candidate.name}
技能：{candidate.skills}
年限：{candidate.years_of_experience}
学历：{candidate.education}
项目经历：{'; '.join(candidate.projects)}"""
        response = self._call_llm(user_msg)
        data = json.loads(response)
        return data

class SchedulerAgent(BaseAgent):
    """调度 Agent：根据面试官专业、负载、日历自动安排面试"""
    def __init__(self, llm: LLMClient):
        prompt = """你是一位面试调度专家。根据候选人的技能方向和面试官的专业、当前负载、可用日历，为候选人匹配最合适的面试官和最早可用时间段。
规则：
- 优先选择专业与候选人技能最匹配的面试官。
- 面试官本周负载不能超过最大负载 max_load。
- 选择面试官日历中最早的可安排时间段。
- 如果无合适面试官或时间，返回空。

输入包含面试官列表(JSON)和候选人信息。输出严格JSON：
{
  "interviewer_id": "面试官ID",
  "date": "YYYY-MM-DD",
  "time_slot": "HH:MM-HH:MM"
}
如果不能安排，返回 {"interviewer_id": "", "date": "", "time_slot": ""}"""
        super().__init__("Scheduler", prompt, llm)

    def schedule(self, candidate: CandidateResume, interviewers: list[Interviewer]) -> dict:
        # 格式化面试官数据
        intv_list = []
        for inv in interviewers:
            intv_list.append({
                "id": inv.id,
                "name": inv.name,
                "expertise": inv.expertise,
                "current_load": inv.current_load,
                "max_load": inv.max_load,
                "available_slots": inv.calendar
            })
        user_msg = f"""面试官列表：
{json.dumps(intv_list, ensure_ascii=False, indent=2)}

候选人信息：
姓名：{candidate.name}
技能：{candidate.skills}
推荐面试的专业方向：{', '.join(candidate.skills[:2])}"""  # 假设用前两个技能作为方向
        response = self._call_llm(user_msg)
        return json.loads(response)

# ========================
# 工作流引擎
# ========================
class RecruitmentWorkflow:
    """协调多个 Agent 的主工作流"""
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.resume_agent = ResumeParserAgent(llm)
        self.match_agent = MatchEvaluatorAgent(llm)
        self.scheduler_agent = SchedulerAgent(llm)

    def process(self, resume_text: str, job: JobRequirement, interviewers: list[Interviewer]) -> Optional[InterviewSchedule]:
        print("="*60)
        print("开始智能招聘流程...")
        # 1. 简历解析
        print("\n[1/3] 简历解析 Agent 工作中...")
        candidate = self.resume_agent.parse(resume_text)
        print(f"解析完成：{candidate.name}, 技能：{candidate.skills}, 年限：{candidate.years_of_experience}")

        # 2. 匹配评估
        print("\n[2/3] 匹配评估 Agent 工作中（长链推理）...")
        eval_result = self.match_agent.evaluate(candidate, job)
        print(f"匹配分数：{eval_result['score']}/100，推荐面试：{eval_result['is_match']}")
        print(f"推理过程：{eval_result['reasoning'][:100]}...")

        if not eval_result.get("is_match"):
            print("候选人未达到面试要求，流程终止。")
            return None

        # 3. 调度面试
        print("\n[3/3] 调度 Agent 工作中...")
        schedule_info = self.scheduler_agent.schedule(candidate, interviewers)
        if not schedule_info.get("interviewer_id"):
            print("无法安排面试：没有合适的面试官或可用时间。")
            return None

        # 找到对应的面试官对象
        assigned_interviewer = next(
            (inv for inv in interviewers if inv.id == schedule_info["interviewer_id"]),
            None
        )
        if not assigned_interviewer:
            print("调度 Agent 返回了无效的面试官 ID。")
            return None

        interview = InterviewSchedule(
            candidate=candidate,
            interviewer=assigned_interviewer,
            date=schedule_info["date"],
            time_slot=schedule_info["time_slot"],
            match_score=eval_result["score"],
            evaluation_detail=eval_result["reasoning"]
        )
        # 更新面试官负载（实际系统中应持久化）
        assigned_interviewer.current_load += 1

        print("\n" + "="*60)
        print("✅ 面试安排成功！")
        print(f"候选人：{interview.candidate.name}")
        print(f"面试官：{interview.interviewer.name}（{interview.interviewer.expertise}）")
        print(f"时间：{interview.date} {interview.time_slot}")
        print(f"匹配得分：{interview.match_score}")
        return interview

# ========================
# 演示运行
# ========================
def main():
    # 1. 初始化 LLM 客户端：优先使用真实 API，否则使用模拟
    if os.getenv("OPENAI_API_KEY"):
        llm = RealOpenAIClient(model="gpt-4o-mini")  # 成本更低的模型也适用
        print("使用 OpenAI 真实 API")
    else:
        llm = MockLLMClient()
        print("未设置 OPENAI_API_KEY，使用模拟 LLM 演示")

    # 2. 定义岗位需求
    job = JobRequirement(
        title="高级后端开发工程师",
        required_skills=["Python", "Java", "微服务", "Docker"],
        preferred_skills=["Kubernetes", "Go", "分布式系统"],
        min_years=4,
        description="负责设计和维护高并发微服务架构，优化系统性能，推动技术栈演进。"
    )

    # 3. 面试官数据（含日历）
    today = datetime(2026, 5, 11)  # 假设当前周一
    interviewers = [
        Interviewer(
            id="int001",
            name="赵工",
            expertise=["Python", "微服务", "分布式"],
            current_load=2,
            max_load=5,
            calendar={
                "2026-05-12": ["09:00-10:00", "14:00-15:00"],
                "2026-05-13": ["10:00-11:00", "15:00-16:00"],
                "2026-05-14": ["11:00-12:00"]
            }
        ),
        Interviewer(
            id="int002",
            name="钱哥",
            expertise=["Java", "Spring Boot", "Kubernetes"],
            current_load=4,
            max_load=5,
            calendar={
                "2026-05-12": ["10:00-11:00"],
                "2026-05-13": ["09:00-10:00"],
                "2026-05-15": ["16:00-17:00"]
            }
        ),
        Interviewer(
            id="int003",
            name="孙姐",
            expertise=["前端", "React", "Vue"],
            current_load=1,
            max_load=5,
            calendar={
                "2026-05-12": ["14:00-15:00"],
                "2026-05-14": ["09:00-10:00"]
            }
        )
    ]

    # 4. 简历文本（模拟申请人）
    resume_zhangsan = """
    张三 | 5年后端开发经验 | 硕士
    邮箱：zhangsan@example.com
    技能：Python, Java, Docker, 微服务架构, React
    项目经历：
    - 电商平台重构：将单体应用拆分为微服务，使用Spring Boot+Docker，QPS从200提升到2000
    - 内部工具链开发：为公司构建CI/CD流水线，集成自动化测试与部署
    教育背景：XX大学 计算机科学 硕士
    """

    # 5. 创建工作流并执行
    workflow = RecruitmentWorkflow(llm)
    result = workflow.process(resume_zhangsan, job, interviewers)

    if result:
        print("\n详细评估报告：")
        print("="*60)
        print(result.evaluation_detail)

if __name__ == "__main__":
    main()