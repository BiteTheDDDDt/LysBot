import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import nonebot

nonebot.init()

from model_env import TEST_MODEL_ENV
from src.plugins.llm_chat import commands, models, roles


class ModelRoutingTests(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(os.environ, TEST_MODEL_ENV, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_general_keeps_its_primary_and_exposes_only_tail_as_shared(self):
        os.environ['MODEL_GENERAL'] = 'openai:general-first | openai:general-second | openai:last'
        self.assertEqual(roles.shared_fallback(), ['openai:general-second', 'openai:last'])
        self.assertEqual(roles.resolve_role('general'), ('openai:general-first', roles.shared_fallback()))
        self.assertEqual(roles.role_config_source('general'), 'MODEL_GENERAL')
        self.assertNotIn('fallback', roles.ROLE_MODEL_KEYS)

    def test_high_volume_tasks_inherit_general_when_unset_or_blank(self):
        for role in ('chat', 'planner', 'participation', 'memory'):
            key = roles.env_key_for(role)
            for empty in ('', '  ', None):
                with self.subTest(role=role, empty=empty):
                    if empty is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = empty
                    self.assertEqual(roles.resolve_role(role), (
                        'cliproxyapi:test-general', ['openai:test-fallback'],
                    ))

    def test_explicit_task_chain_uses_fallback_without_adding_general(self):
        for role in ('chat', 'planner', 'participation', 'memory'):
            key = roles.env_key_for(role)
            os.environ[key] = 'openai:first | openai:second'
            self.assertEqual(roles.resolve_role(role), ('openai:first', ['openai:second', 'openai:test-fallback']))
            self.assertEqual(roles.role_config_source(role), key)

    def test_empty_local_slots_cannot_be_hidden_by_shared_fallback(self):
        os.environ['MODEL_MEMORY'] = ' | '
        with self.assertRaisesRegex(ValueError, 'MODEL_MEMORY'):
            roles.resolve_role('memory')

    def test_legacy_uses_private_general_backups_and_one_shared_tail(self):
        os.environ.update(MODEL_GENERAL='openai:g | openai:private',
                          MODEL_FALLBACK='openai:shared | openai:shared')
        self.assertEqual(roles.resolve_role('general'), ('openai:g', ['openai:private', 'openai:shared', 'openai:shared']))
        self.assertEqual(roles.resolve_role('chat'), ('openai:test-chat', ['openai:shared', 'openai:shared']))
        os.environ['MODEL_PLANNER'] = ''
        self.assertEqual(roles.resolve_role('planner'), roles.resolve_role('general'))
        os.environ['MODEL_FALLBACK'] = ''
        self.assertEqual(roles.resolve_role('chat'), ('openai:test-chat', []))
        self.assertEqual(roles.resolve_role('planner'), ('openai:g', ['openai:private']))

    def test_legacy_memory_requires_agreement_including_inherited_general(self):
        os.environ.pop('MODEL_MEMORY')
        os.environ.update(MODEL_SUMMARY='openai:m | openai:m', MODEL_IMPORTANT_INFO='openai:m|openai:m')
        self.assertEqual(roles.resolve_role('memory'), ('openai:m', ['openai:m']))
        self.assertEqual(roles.resolve_role('chat'), ('openai:test-chat', []))
        for different in ('openai:other', ''):
            os.environ['MODEL_IMPORTANT_INFO'] = different
            self.assertTrue(any('MODEL_MEMORY' in e for e in roles.validate_all()))
        os.environ['MODEL_MEMORY'] = 'openai:chosen'
        self.assertEqual(roles.resolve_role('memory'), ('openai:chosen', []))

    def test_duplicates_remain_ordered_retry_slots(self):
        os.environ['MODEL_GENERAL'] = 'openai:a | openai:a | openai:b | openai:b | openai:c | openai:a'
        self.assertEqual(roles.resolve_role('general'), (
            'openai:a', ['openai:a', 'openai:b', 'openai:b', 'openai:c', 'openai:a'],
        ))
        self.assertEqual(roles.shared_fallback(), ['openai:a', 'openai:b', 'openai:b', 'openai:c', 'openai:a'])

    def test_no_role_keeps_duplicate_global_fallbacks_including_primary(self):
        os.environ['MODEL_CHAT'] = 'openai:a'
        os.environ['MODEL_GENERAL'] = 'openai:g | openai:a | openai:b | openai:a'
        manager = models.ModelManager()
        for explicit in (None, 'openai:a', 'openai:b'):
            with self.subTest(model=explicit):
                primary = explicit or 'openai:a'
                self.assertEqual(manager._resolve_candidates(role=None, model=explicit), (
                    primary, [primary, 'openai:a', 'openai:b', 'openai:a'],
                ))

    def test_session_override_keeps_every_configured_retry_slot(self):
        os.environ['MODEL_CHAT'] = 'openai:a | openai:b | openai:a'
        os.environ['MODEL_GENERAL'] = 'openai:g | openai:b | openai:a'
        manager = models.ModelManager()
        configured = ['openai:a', 'openai:b', 'openai:a', 'openai:b', 'openai:a']
        for explicit, expected in ((None, configured), ('openai:a', configured),
                                   ('openai:b', ['openai:b', *configured])):
            with self.subTest(model=explicit):
                primary, candidates = manager._resolve_candidates(role='chat', model=explicit)
                self.assertEqual(primary, explicit or 'openai:a')
                self.assertEqual(candidates, expected)

    def test_tools_never_inherit_text_models(self):
        os.environ['MODEL_GENERAL'] = 'openai:g | openai:ordinary-text'
        for role in ('search', 'vision', 'tts', 'image_gen'):
            key = roles.env_key_for(role)
            self.assertEqual(roles.resolve_role(role), (TEST_MODEL_ENV[key], []))
            os.environ.pop(key)
            with self.assertRaisesRegex(ValueError, key):
                roles.resolve_role(role)

    def test_missing_general_and_empty_chain_fail_explicitly(self):
        os.environ.pop('MODEL_GENERAL')
        self.assertTrue(any('MODEL_GENERAL' in error for error in roles.validate_all()))
        os.environ['MODEL_GENERAL'] = ' | '
        with self.assertRaisesRegex(ValueError, '不能为空'):
            roles.resolve_role('general')

    def test_unknown_role_does_not_silently_use_general(self):
        with self.assertRaisesRegex(ValueError, '未知'):
            roles.resolve_role('summmary')
        self.assertNotIn('apology', roles.ROLE_MODEL_KEYS)

    def test_legacy_settings_are_reported_instead_of_silently_ignored(self):
        os.environ['ROLE_BRIEFING'] = 'openai:legacy'
        errors = roles.validate_all()
        self.assertEqual(len(errors), 1)
        self.assertIn('ROLE_BRIEFING', errors[0])
        self.assertIn('迁移', errors[0])

    def test_startup_rejects_incompatible_tool_fallback(self):
        os.environ['MODEL_SEARCH'] = 'dashscope:test-search | openai:ordinary-text'
        errors = roles.validate_all()
        self.assertTrue(any('MODEL_SEARCH' in e and 'ordinary-text' in e for e in errors))

    def test_global_provider_key_does_not_make_search_usable(self):
        with patch.object(roles, 'provider_configured', side_effect=lambda p: p != 'dashscope'):
            errors = roles.validate_all()
        self.assertTrue(any('MODEL_SEARCH' in e and 'API key' in e for e in errors))

    def test_disabled_media_does_not_require_media_models(self):
        for key in ('MODEL_TTS', 'MODEL_IMAGE_GEN'):
            os.environ.pop(key)
        with patch.dict("os.environ", {"MODEL_TTS": ""}), patch.dict("os.environ", {"MODEL_IMAGE_GEN": ""}):
            self.assertEqual(roles.validate_all(), [])

    def test_image_validation_is_independent_of_general_model(self):
        os.environ["MODEL_GENERAL"]="openai:text-only"
        with patch.dict("os.environ", {"MODEL_IMAGE_GEN": "cliproxyapi:gpt-image-test"}):
            self.assertNotIn("image_driver", roles.ROLE_MODEL_KEYS)
            self.assertEqual(roles.validate_all(),[])

    def test_direct_image_backup_can_cover_incompatible_general_models(self):
        os.environ['MODEL_GENERAL'] = 'openai:text-only'
        os.environ['MODEL_IMAGE_GEN'] = 'cliproxyapi:gpt-image-test | openai:gpt-image-backup'
        self.assertEqual(roles.validate_all(), [])

    def test_removed_driver_setting_is_reported(self):
        os.environ['MODEL_IMAGE_DRIVER'] = 'cliproxyapi:old-driver'
        self.assertTrue(any('MODEL_IMAGE_DRIVER 已停用' in e for e in roles.validate_all()))

    def test_runtime_search_filter_also_rejects_explicit_text_override(self):
        _, candidates = models.model_manager._resolve_candidates(
            role='search', model='openai:session-model',
        )
        self.assertEqual(candidates, ['dashscope:test-search'])

    def test_chat_session_override_still_keeps_configured_backups(self):
        primary, candidates = models.model_manager._resolve_candidates(
            role='chat', model='openai:session-model',
        )
        self.assertEqual(primary, 'openai:session-model')
        self.assertEqual(candidates, ['openai:session-model', 'openai:test-chat', 'openai:test-fallback'])


class RoutingExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_shutdown_releases_all_clients_even_if_one_close_fails(self):
        manager = models.ModelManager()
        first, last = AsyncMock(side_effect=RuntimeError()), AsyncMock()
        adapters = {
            "one": SimpleNamespace(client=SimpleNamespace(close=first)),
            "native": SimpleNamespace(),
            "two": SimpleNamespace(client=SimpleNamespace(close=last)),
        }
        with patch.object(manager, "_adapters", adapters):
            await manager.close_clients()
            await manager.close_clients()
            self.assertFalse(manager._adapters)
        first.assert_awaited_once()
        last.assert_awaited_once()

    async def test_anthropic_messages_path_accepts_versioned_and_unversioned_roots(self):
        for suffix in ("", "/", "/v1", "/v1/"):
            with self.subTest(suffix=suffix), patch("httpx.AsyncClient") as client:
                response = Mock()
                response.json.return_value = {"content": [{"text": "ok"}]}
                post = client.return_value.__aenter__.return_value.post
                post.return_value = response
                adapter = models.ClaudeAdapter("test", "test", "https://example.test/ai" + suffix, "demo")
                await adapter.chat([models.Message("user", "你好")])
                self.assertEqual(post.await_args.args[0], "https://example.test/ai/v1/messages")

    async def test_retry_same_model_after_other_candidate_and_stop_at_first_success(self):
        for role, first, second in (
            ('chat', 'openai:a', 'openai:b'),
            ('vision', 'google:gemma-a', 'google:gemma-b'),
        ):
            for retry in (False, True):
                with self.subTest(role=role, retry=retry):
                    env = {**TEST_MODEL_ENV, roles.env_key_for(role): f'{first} | {second} | {first}'}
                    manager = models.ModelManager()
                    outcomes = ([RuntimeError('first attempt unavailable')] if retry else [])
                    first_call = AsyncMock(side_effect=[*outcomes, models.ChatResponse('成功')])
                    second_call = AsyncMock(side_effect=RuntimeError('second candidate unavailable'))
                    adapters = {
                        first: SimpleNamespace(chat=first_call, chat_with_images=first_call),
                        second: SimpleNamespace(chat=second_call, chat_with_images=second_call),
                    }
                    with (
                        patch.dict(os.environ, env, clear=True),
                        patch.object(manager, 'get_or_build_adapter', side_effect=adapters.__getitem__) as build,
                        patch.object(models, 'start_call') as start,
                        patch.object(models, 'finish_call') as finish,
                    ):
                        messages = [models.Message(role='user', content='测试请求')]
                        if role == 'vision':
                            result = await manager.chat_with_images(messages, ['test-image'])
                        else:
                            result = await manager.chat(messages, role=role)
                    expected = [first, second, first] if retry else [first]
                    self.assertEqual([call.args[0] for call in build.call_args_list], expected)
                    self.assertEqual(first_call.await_count, 2 if retry else 1)
                    self.assertEqual(second_call.await_count, 1 if retry else 0)
                    self.assertEqual(str(result), '成功')
                    self.assertEqual(result.model_spec, first)
                    self.assertEqual(result.primary_spec, first)
                    self.assertEqual(result.fallback_attempt, len(expected) - 1)
                    self.assertEqual([call.kwargs['extra']['attempt'] for call in start.call_args_list],
                                     list(range(len(expected))))
                    self.assertEqual([call.kwargs['fallback_attempt'] for call in finish.call_args_list],
                                     list(range(len(expected))))

    async def test_search_failure_does_not_call_plain_text_fallback(self):
        env = {**TEST_MODEL_ENV, 'MODEL_SEARCH': 'dashscope:first | dashscope:second'}
        adapter = SimpleNamespace(chat=AsyncMock(side_effect=RuntimeError('search unavailable')))
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(models.model_manager, 'get_or_build_adapter', return_value=adapter) as build,
            patch.object(models, 'start_call'),
            patch.object(models, 'finish_call'),
        ):
            with self.assertRaisesRegex(RuntimeError, 'search unavailable'):
                await models.model_manager.chat([models.Message(role='user', content='search')], role='search')
        self.assertEqual([c.args[0] for c in build.call_args_list], ['dashscope:first', 'dashscope:second'])
        for call in adapter.chat.await_args_list:
            self.assertTrue(call.kwargs['extra_body']['enable_search'])

    async def test_jrrp_uses_planned_chat_without_a_session_override(self):
        event = SimpleNamespace(user_id=123, sender=SimpleNamespace(card='', nickname='Tester'))
        with (
            patch.dict(os.environ, TEST_MODEL_ENV, clear=True),
            patch.object(commands.memory_manager, 'get_session_model', return_value='openai:chat-override'),
            patch.object(commands, '_build_jrrp_memory_context', AsyncMock(return_value=('', []))),
            patch.object(commands, '_record_command_interaction', AsyncMock()),
            patch.object(commands.jrrp_cmd, 'send', AsyncMock()),
            patch.object(commands.model_manager, 'run_turn', AsyncMock(return_value='50')) as chat,
        ):
            await commands.handle_jrrp(event)
        kwargs = chat.await_args.kwargs
        self.assertEqual(kwargs['role'], 'chat')
        self.assertEqual(kwargs['reply_policy'].scene, 'jrrp')
        self.assertIsNone(kwargs.get('model'))

    async def test_status_is_one_image_without_loading_history(self):
        from src.plugins.llm_chat import status, status_card

        event = SimpleNamespace(user_id=123, self_id=12345678)
        with (
            patch.dict(os.environ, TEST_MODEL_ENV, clear=True),
            patch.object(commands.memory_manager, 'get_history', AsyncMock()) as history,
            patch.object(commands.memory_manager, 'get_session_model', return_value='openai:chat-override'),
            patch.object(status.usage_db, 'recent_candidates', AsyncMock(return_value=[])),
            patch.object(status, 'last_reply_path', AsyncMock(return_value=None)),
            patch.object(status_card, 'render_status_card', wraps=status_card.render_status_card) as render,
            patch.object(commands.status_cmd, 'send', AsyncMock()) as send,
            patch.object(commands.status_cmd, 'finish', AsyncMock()) as finish,
        ):
            await commands.handle_status(event)
        history.assert_not_awaited()
        send.assert_not_awaited()
        finish.assert_awaited_once()
        self.assertEqual(finish.await_args.args[0].type, 'image')
        snapshot = render.call_args.args[0]
        self.assertEqual(snapshot["override"], "openai:chat-override")
        self.assertEqual(snapshot["accounts"][0]["suffix"], "5678")
        self.assertNotIn("12345678", str(snapshot))
        self.assertNotIn("MODEL_", str(snapshot))
