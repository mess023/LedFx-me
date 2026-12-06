from aiohttp import web

from ledfx.api import RestEndpoint


class EffectTriggerEndpoint(RestEndpoint):
    ENDPOINT_PATH = "/api/virtuals/{virtual_id}/effects/trigger"

    async def post(self, virtual_id: str) -> web.Response:
        """
        Fires the trigger of the active effect of a virtual, for effects that
        have one (such as the flash of Flare)

        Args:
            virtual_id (str): The ID of the virtual whose effect to trigger

        Returns:
            web.Response: success, or an error if the virtual or its effect has no trigger
        """
        virtual = self._ledfx.virtuals.get(virtual_id)
        if virtual is None:
            return await self.invalid_request(f"Virtual with ID {virtual_id} not found")

        trigger = getattr(virtual.active_effect, "trigger", None)
        if not callable(trigger):
            return await self.invalid_request(
                f"The active effect of virtual {virtual_id} has no trigger"
            )

        trigger()
        return await self.bare_request_success({"status": "success"})
