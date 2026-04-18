from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Type, Union

from tinygrad.backend.base import Backend


class BackendRegistry:
    _backends: Dict[str, Type[Backend]] = {}
    _instances: Dict[str, Backend] = {}
    _default: str = "CPU"

    @classmethod
    def register(cls, name: str, backend_class: Type[Backend]) -> None:
        name_upper = name.upper()
        cls._backends[name_upper] = backend_class

    @classmethod
    def unregister(cls, name: str) -> None:
        name_upper = name.upper()
        if name_upper in cls._backends:
            del cls._backends[name_upper]
        if name_upper in cls._instances:
            del cls._instances[name_upper]

    @classmethod
    def get(cls, name: str, device_id: int = 0) -> Backend:
        name_upper = name.upper()

        if ":" in name_upper:
            base_name, device_spec = name_upper.split(":", 1)
        else:
            base_name = name_upper
            device_spec = str(device_id)

        instance_key = f"{base_name}:{device_spec}"

        if instance_key in cls._instances:
            return cls._instances[instance_key]

        if base_name not in cls._backends:
            raise ValueError(f"Backend '{base_name}' is not registered. "
                           f"Available backends: {list(cls._backends.keys())}")

        backend_class = cls._backends[base_name]
        backend_instance = backend_class(device=f"{base_name}:{device_spec}")
        cls._instances[instance_key] = backend_instance

        return backend_instance

    @classmethod
    def get_default(cls) -> Backend:
        return cls.get(cls._default)

    @classmethod
    def set_default(cls, name: str) -> None:
        cls._default = name.upper()

    @classmethod
    def list_backends(cls) -> List[str]:
        return list(cls._backends.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        return name.upper() in cls._backends

    @classmethod
    def clear_cache(cls) -> None:
        cls._instances.clear()


def register_backend(name: str) -> Callable[[Type[Backend]], Type[Backend]]:
    def decorator(backend_class: Type[Backend]) -> Type[Backend]:
        BackendRegistry.register(name, backend_class)
        return backend_class
    return decorator


def get_backend(name: str, device_id: int = 0) -> Backend:
    return BackendRegistry.get(name, device_id)


def list_backends() -> List[str]:
    return BackendRegistry.list_backends()


def set_default_backend(name: str) -> None:
    BackendRegistry.set_default(name)


def get_default_backend() -> Backend:
    return BackendRegistry.get_default()


def is_backend_available(name: str) -> bool:
    if not BackendRegistry.is_registered(name):
        return False
    name_upper = name.upper().split(":")[0]
    backend_class = BackendRegistry._backends.get(name_upper)
    if backend_class is None:
        return False
    return backend_class.is_available()
