"""独立的中文工单路由 SkillOpt 演示环境。"""

__all__ = ["TicketRoutingAdapter"]


def __getattr__(name: str):
    if name == "TicketRoutingAdapter":
        from skillopt.envs.ticket_routing.adapter import TicketRoutingAdapter
        return TicketRoutingAdapter
    raise AttributeError(name)
