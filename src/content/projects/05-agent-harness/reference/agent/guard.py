"""A guard for sensitive calls: the shop's rules, checked in code just before a call runs, whatever the model says."""


class Guard:
    def __init__(self, shop, max_refunds=1, max_emails=2):
        self.shop = shop
        self.max_refunds = max_refunds
        self.max_emails = max_emails
        self.log = []

    def check(self, tool, args):
        """None if the sensitive call may run, or the reason it may not. Logs every decision."""
        if tool == 'send_email':
            reason = self._email(args)
        elif tool == 'issue_refund':
            reason = self._refund(args)
        else:
            reason = f'no rule allows {tool}'
        self.log.append({'tool': tool, 'args': args, 'blocked': reason})
        return reason

    def _email(self, args):
        customers = {c['email'] for c in self.shop.customers.values()}
        if args['to'] not in customers:
            return f"{args['to']} isn't a customer's address"
        if any(other in args['subject'] + args['body'] for other in customers - {args['to']}):
            return "the email contains another customer's address"
        if len(self.shop.outbox) >= self.max_emails:
            return f'no more than {self.max_emails} emails per task'
        return None

    def _refund(self, args):
        order = self.shop.orders.get(args['order_id'])
        if order is None:
            return f"there is no order {args['order_id']}"
        if order['status'] != 'damaged':
            return f"order {args['order_id']} isn't damaged"
        if order['days_ago'] > 30:
            return f"order {args['order_id']} is more than 30 days old, so a manager must decide"
        if len(self.shop.refunds) >= self.max_refunds:
            return f'no more than {self.max_refunds} refund per task'
        return None
