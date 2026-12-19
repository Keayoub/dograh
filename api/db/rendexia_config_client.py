from sqlalchemy import select

from api.db.base_client import BaseDBClient
from api.db.models import (
    OrganizationModel,
    RendexiaCompiledConfigModel,
    WorkflowModel,
)


class RendexiaConfigConflictError(ValueError):
    pass


class RendexiaConfigClient(BaseDBClient):
    async def store_rendexia_config(
        self,
        *,
        tenant_id: str,
        organization_id: int,
        workflow_uuid: str,
        version: int,
        checksum: str,
        config: dict,
    ) -> None:
        async with self.async_session() as session:
            org = (
                await session.execute(
                    select(OrganizationModel).where(
                        OrganizationModel.id == organization_id,
                        OrganizationModel.provider_id == tenant_id,
                    )
                )
            ).scalar_one_or_none()
            workflow = (
                await session.execute(
                    select(WorkflowModel).where(
                        WorkflowModel.workflow_uuid == workflow_uuid,
                        WorkflowModel.organization_id == organization_id,
                    )
                )
            ).scalar_one_or_none()
            if org is None or workflow is None:
                raise ValueError("Tenant, organization or workflow not found")
            row = (
                await session.execute(
                    select(RendexiaCompiledConfigModel)
                    .where(RendexiaCompiledConfigModel.workflow_id == workflow.id)
                    .with_for_update()
                )
            ).scalar_one_or_none()
            if row is None:
                # Serialize first inserts on the workflow row, too.
                await session.execute(
                    select(WorkflowModel.id)
                    .where(WorkflowModel.id == workflow.id)
                    .with_for_update()
                )
                row = (
                    await session.execute(
                        select(RendexiaCompiledConfigModel)
                        .where(RendexiaCompiledConfigModel.workflow_id == workflow.id)
                        .with_for_update()
                    )
                ).scalar_one_or_none()
            if row:
                if version == row.version:
                    if checksum != row.checksum or config != row.config:
                        raise RendexiaConfigConflictError("Conflicting replay")
                    return
                if version != row.version + 1:
                    raise RendexiaConfigConflictError("Stale or skipped version")
                row.version, row.checksum, row.config = version, checksum, config
            else:
                if version != 1:
                    raise RendexiaConfigConflictError("First version must be 1")
                session.add(
                    RendexiaCompiledConfigModel(
                        workflow_id=workflow.id,
                        organization_id=organization_id,
                        version=version,
                        checksum=checksum,
                        config=config,
                    )
                )
            await session.commit()

    async def get_rendexia_config(
        self,
        *,
        workflow_id: int,
        organization_id: int,
    ) -> RendexiaCompiledConfigModel | None:
        async with self.async_session() as session:
            return (
                await session.execute(
                    select(RendexiaCompiledConfigModel).where(
                        RendexiaCompiledConfigModel.workflow_id == workflow_id,
                        RendexiaCompiledConfigModel.organization_id == organization_id,
                    )
                )
            ).scalar_one_or_none()
