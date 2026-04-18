from __future__ import annotations
from typing import Any, TypeVar, Generic, Type, Optional, Callable, Protocol, runtime_checkable
from dataclasses import dataclass, field
from collections import defaultdict
import functools
import importlib
import sys

T = TypeVar('T')
InterfaceT = TypeVar('InterfaceT', bound=type)

@dataclass
class Implementation:
    """接口实现的元数据"""
    interface: type
    implementation: type
    singleton: bool = False
    factory: Callable[..., Any] | None = None
    _instance: Any = None

class Registry:
    """
    依赖注入注册中心
    
    用于解耦模块间的直接依赖，通过接口抽象实现依赖注入。
    
    使用方式:
        # 注册实现
        Registry.register(IBuffer, Buffer)
        
        # 获取实现（延迟导入）
        Registry.register_lazy('tinygrad.device', 'IBuffer', 'Buffer')
        
        # 获取实现类
        Buffer = Registry.get(IBuffer)
        
        # 创建实例
        buf = Registry.get_instance(IBuffer, device, size, dtype)
    """
    _implementations: dict[type, Implementation] = {}
    _lazy_registrations: dict[type, tuple[str, str]] = {}
    _factories: dict[type, Callable[..., Any]] = {}
    
    @classmethod
    def register(cls, interface: type, implementation: type, *, singleton: bool = False, 
                 factory: Callable[..., Any] | None = None) -> None:
        """
        注册一个接口的实现
        
        Args:
            interface: 接口类型（Protocol或抽象基类）
            implementation: 实现类
            singleton: 是否为单例
            factory: 可选的工厂函数，用于创建实例
        """
        cls._implementations[interface] = Implementation(
            interface=interface,
            implementation=implementation,
            singleton=singleton,
            factory=factory
        )
    
    @classmethod
    def register_lazy(cls, interface: type, module_name: str, class_name: str) -> None:
        """
        延迟注册一个实现（按需导入）
        
        Args:
            interface: 接口类型
            module_name: 模块名（如 'tinygrad.device'）
            class_name: 类名（如 'Buffer'）
        """
        cls._lazy_registrations[interface] = (module_name, class_name)
    
    @classmethod
    def _resolve_lazy(cls, interface: type) -> type:
        """解析延迟注册的实现"""
        if interface not in cls._lazy_registrations:
            raise KeyError(f"Interface {interface} not registered")
        
        module_name, class_name = cls._lazy_registrations[interface]
        module = importlib.import_module(module_name)
        implementation = getattr(module, class_name)
        
        if interface in cls._implementations:
            del cls._lazy_registrations[interface]
        
        return implementation
    
    @classmethod
    def get(cls, interface: type[InterfaceT]) -> type[InterfaceT]:
        """
        获取接口的实现类
        
        Args:
            interface: 接口类型
            
        Returns:
            实现类
        """
        if interface in cls._implementations:
            return cls._implementations[interface].implementation
        
        return cls._resolve_lazy(interface)
    
    @classmethod
    def get_instance(cls, interface: type[InterfaceT], *args, **kwargs) -> InterfaceT:
        """
        获取接口的实现实例
        
        Args:
            interface: 接口类型
            *args, **kwargs: 传递给构造函数的参数
            
        Returns:
            实现实例
        """
        impl: Implementation | None = cls._implementations.get(interface)
        
        if impl is None:
            implementation = cls._resolve_lazy(interface)
            return implementation(*args, **kwargs)
        
        if impl.factory:
            return impl.factory(*args, **kwargs)
        
        if impl.singleton:
            if impl._instance is None:
                impl._instance = impl.implementation(*args, **kwargs)
            return impl._instance
        
        return impl.implementation(*args, **kwargs)
    
    @classmethod
    def has(cls, interface: type) -> bool:
        """检查接口是否已注册"""
        return interface in cls._implementations or interface in cls._lazy_registrations
    
    @classmethod
    def clear(cls) -> None:
        """清空所有注册（用于测试）"""
        cls._implementations.clear()
        cls._lazy_registrations.clear()


class Injector:
    """
    依赖注入器
    
    用于在类中声明依赖，实现控制反转。
    
    使用方式:
        class MyClass:
            # 声明依赖
            _dependencies = {
                'buffer_impl': IBuffer,
                'device_impl': IDevice
            }
            
            def __init__(self):
                self._inject()
            
            def _inject(self):
                Injector.inject(self)
    """
    
    @staticmethod
    def inject(obj: Any, dependencies: dict[str, type] | None = None) -> None:
        """
        注入依赖到对象
        
        Args:
            obj: 目标对象
            dependencies: 依赖映射 {属性名: 接口类型}
        """
        if dependencies is None:
            dependencies = getattr(obj, '_dependencies', {})
        
        for attr_name, interface in dependencies.items():
            if not hasattr(obj, attr_name):
                setattr(obj, attr_name, Registry.get(interface))
    
    @staticmethod
    def lazy_inject(obj: Any, dependencies: dict[str, type]) -> property:
        """
        创建延迟注入的属性
        
        Args:
            obj: 目标对象
            dependencies: 依赖映射
            
        Returns:
            property描述符
        """
        def make_getter(interface: type):
            @functools.cached_property
            def getter(self):
                return Registry.get(interface)
            return getter
        
        for attr_name, interface in dependencies.items():
            setattr(type(obj), attr_name, make_getter(interface))


def inject(*deps: tuple[str, type]) -> Callable[[type[T]], type[T]]:
    """
    类装饰器：声明依赖
    
    使用方式:
        @inject('buffer', IBuffer)
        class MyClass:
            def use_buffer(self):
                return self.buffer(device='CPU', size=100)
    """
    def decorator(cls: type[T]) -> type[T]:
        original_init = cls.__init__
        
        @functools.wraps(original_init)
        def new_init(self, *args, **kwargs):
            for attr_name, interface in deps:
                if not hasattr(self, attr_name):
                    setattr(self, attr_name, Registry.get(interface))
            original_init(self, *args, **kwargs)
        
        cls.__init__ = new_init
        return cls
    return decorator


class ModuleLoader:
    """
    模块延迟加载器
    
    用于解决循环依赖问题，通过延迟导入避免导入时循环。
    
    使用方式:
        # 在模块顶部
        from tinygrad.core.registry import ModuleLoader
        
        # 延迟导入
        Tensor = ModuleLoader.lazy_import('tinygrad.tensor', 'Tensor')
        UOp = ModuleLoader.lazy_import('tinygrad.uop.ops', 'UOp')
        
        # 使用时自动导入
        t = Tensor([1, 2, 3])
    """
    
    _cache: dict[str, Any] = {}
    
    @classmethod
    def lazy_import(cls, module_name: str, attr_name: str) -> _LazyModule:
        """
        创建延迟导入的代理
        
        Args:
            module_name: 模块名
            attr_name: 属性名
            
        Returns:
            延迟导入代理对象
        """
        return _LazyModule(module_name, attr_name)


class _LazyModule:
    """延迟导入的模块/类代理"""
    
    __slots__ = ('_module_name', '_attr_name', '_loaded', '_value')
    
    def __init__(self, module_name: str, attr_name: str):
        self._module_name = module_name
        self._attr_name = attr_name
        self._loaded = False
        self._value = None
    
    def _load(self) -> Any:
        if not self._loaded:
            module = importlib.import_module(self._module_name)
            self._value = getattr(module, self._attr_name)
            self._loaded = True
        return self._value
    
    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)
    
    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)
    
    def __instancecheck__(self, instance: Any) -> bool:
        return isinstance(instance, self._load())
    
    def __subclasscheck__(self, subclass: Any) -> bool:
        return issubclass(subclass, self._load())


def with_mixin(*mixins: type) -> Callable[[type[T]], type[T]]:
    """
    混入装饰器：在类定义时混入多个基类
    
    用于解决循环依赖中的基类导入问题。
    
    使用方式:
        @with_mixin(OpMixin)
        class UOp:
            pass
    """
    def decorator(cls: type[T]) -> type[T]:
        return type(cls.__name__, mixins + (cls,), dict(cls.__dict__))
    return decorator


class CircularDependencyGuard:
    """
    循环依赖防护
    
    用于检测和报告循环依赖。
    """
    
    _import_stack: list[str] = []
    _cycles: set[tuple[str, ...]] = set()
    
    @classmethod
    def enter(cls, module_name: str) -> bool:
        """
        进入模块导入
        
        Returns:
            True if this entry would cause a cycle
        """
        if module_name in cls._import_stack:
            idx = cls._import_stack.index(module_name)
            cycle = tuple(cls._import_stack[idx:]) + (module_name,)
            cls._cycles.add(cycle)
            return True
        cls._import_stack.append(module_name)
        return False
    
    @classmethod
    def exit(cls, module_name: str) -> None:
        """退出模块导入"""
        if cls._import_stack and cls._import_stack[-1] == module_name:
            cls._import_stack.pop()
    
    @classmethod
    def get_cycles(cls) -> set[tuple[str, ...]]:
        """获取所有检测到的循环"""
        return cls._cycles.copy()
    
    @classmethod
    def clear(cls) -> None:
        """清空状态"""
        cls._import_stack.clear()
        cls._cycles.clear()
